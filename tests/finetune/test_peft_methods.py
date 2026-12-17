"""PEFT method coverage."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import meristax.finetune as mxft


def test_lora_fa_identity_and_trainable_B_only(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    model = mxft.apply_lora_fa(
        tiny_vision_transformer,
        mxft.LoRAFAConfig(rank=2, alpha=4.0),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(
            mode="peft",
            method_name="lora_fa",
            train_head=False,
        ),
    )

    assert jnp.allclose(tiny_vision_transformer(x), model(x), atol=1e-6)
    assert plan.trainable.blocks[0].attn.qkv.lora_fa_B is not None
    assert plan.trainable.blocks[0].attn.qkv.frozen_A is None
    assert plan.trainable.blocks[0].attn.qkv.correction_matrix is None
    assert set(plan.report.trainable_by_label) == {"lora_fa_B_decay"}


def test_adalora_orthogonality_aux_loss_spec_is_explicit(tiny_vision_transformer):
    model = mxft.apply_adalora(
        tiny_vision_transformer,
        mxft.AdaLoRAConfig(
            rank=2,
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
        key=jr.PRNGKey(11),
    )
    module_loss = model.blocks[0].attn.proj.orthogonality_loss()
    spec = mxft.adalora_orthogonality_aux_loss_spec(coefficient_hint=0.25)
    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(
            mode="peft",
            method_name="adalora",
            train_head=False,
        ),
        aux_losses=(spec,),
    )

    assert jnp.allclose(mxft.adalora_orthogonality_loss(model), module_loss)
    assert jnp.allclose(
        mxft.adalora_orthogonality_loss(model, coefficient=0.25),
        module_loss * 0.25,
    )
    assert plan.aux_losses == (spec,)
    assert spec.registry_key == "meristax.adalora_orthogonality_loss"
    assert spec.reduction == "sum"


@pytest.mark.parametrize(
    "scaling, expected", (("alpha_over_r", 2.0), ("alpha_over_sqrt_r", 4.0))
)
def test_adalora_honors_configured_scaling_mode(
    tiny_vision_transformer, scaling, expected
):
    model = mxft.apply_adalora(
        tiny_vision_transformer,
        mxft.AdaLoRAConfig(
            rank=4,
            alpha=8.0,
            scaling=scaling,
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
        key=jr.PRNGKey(13),
    )
    _, module = mxft.iter_adalora_modules(model)[0]

    assert module.scaling == pytest.approx(expected)
    assert module.merge().unmerge().scaling == pytest.approx(expected)


def test_adalora_rejects_dropout_it_cannot_apply(tiny_vision_transformer):
    with pytest.raises(ValueError, match="dropout"):
        mxft.apply_adalora(
            tiny_vision_transformer,
            mxft.AdaLoRAConfig(rank=2, dropout=0.1),
            key=jr.PRNGKey(14),
        )


def test_adalora_rank_pattern_zeros_singulars_without_persistent_mask(
    tiny_vision_transformer,
):
    model = mxft.apply_adalora(
        tiny_vision_transformer,
        mxft.AdaLoRAConfig(
            rank=3,
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
        key=jr.PRNGKey(12),
    )
    path, module = mxft.iter_adalora_modules(model)[0]
    singular = jnp.asarray([1.0, 2.0, 3.0], dtype=module.singular.dtype)
    model = eqx.tree_at(
        lambda tree: mxft.iter_adalora_modules(tree)[0][1].singular,
        model,
        singular,
    )
    rank_groups = mxft.lora_rank_groups(model)
    name = mxft.path_to_str(path)

    masked = mxft.apply_lora_rank_pattern(
        model,
        {name: jnp.asarray([True, False, True])},
    )
    masked_module = mxft.iter_adalora_modules(masked)[0][1]

    assert rank_groups == {name: 3}
    assert masked_module.final_mask is None
    assert jnp.allclose(masked_module.singular, jnp.asarray([1.0, 0.0, 3.0]))

    final = mxft.apply_lora_rank_pattern(
        model,
        {name: jnp.asarray([False, True, True])},
        final=True,
    )
    final_module = mxft.iter_adalora_modules(final)[0][1]

    assert jnp.array_equal(final_module.final_mask, jnp.asarray([False, True, True]))
    assert jnp.allclose(final_module.singular, jnp.asarray([0.0, 2.0, 3.0]))


@jax.default_matmul_precision("highest")
def test_lora_fa_custom_vjp_freezes_A_and_corrects_B_gradient(tiny_vision_transformer):
    x = jnp.ones((4,), dtype=jnp.float32)
    model = mxft.apply_lora_fa(
        tiny_vision_transformer,
        mxft.LoRAFAConfig(
            rank=2,
            alpha=4.0,
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
        key=jr.PRNGKey(0),
    )
    module = model.blocks[0].attn.proj

    grads = eqx.filter_grad(lambda m: jnp.sum(m(x)))(module)
    a = np.asarray(module.frozen_A, np.float64)
    raw = np.outer(np.ones(4), a @ np.asarray(x)) * 2.0
    expected_B = raw @ np.linalg.inv(a @ a.T + module.gram_ridge * np.eye(2)) / 4.0

    assert jnp.array_equal(grads.frozen_A, jnp.zeros_like(module.frozen_A))
    assert jnp.allclose(grads.lora_fa_B, expected_B, atol=1e-6)


def test_fourierft_identity_trainables_and_merge_equivalence(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    model = mxft.apply_fourierft(
        tiny_vision_transformer,
        mxft.FourierFTConfig(
            num_coefficients=2,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(1),
    )
    module = model.blocks[0].attn.proj
    trained_module = eqx.tree_at(
        lambda m: m.coefficients_real,
        module,
        jnp.ones_like(module.coefficients_real) * 0.05,
    )
    trained = eqx.tree_at(lambda m: m.blocks[0].attn.proj, model, trained_module)
    merged = mxft.merge_fourierft(trained)
    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(
            mode="peft",
            method_name="fourierft",
            train_head=False,
        ),
    )

    assert jnp.allclose(tiny_vision_transformer(x), model(x), atol=1e-6)
    assert module.frequency_selection == "random"
    assert (
        module.transform_normalization
        == "jax.numpy.fft.ifft default 1/n inverse scaling"
    )
    assert module.reshape_convention == "row_major_flatten_out_in"
    assert plan.trainable.blocks[0].attn.proj.coefficients_real is not None
    assert plan.trainable.blocks[0].attn.proj.frequency_indices is None
    assert jnp.allclose(trained(x), merged(x), atol=1e-6)


def test_fourierft_default_targets_attention_qkv_and_proj(tiny_vision_transformer):
    tuned = mxft.apply_fourierft(
        tiny_vision_transformer,
        mxft.FourierFTConfig(num_coefficients=2),
        key=jr.PRNGKey(0),
    )

    # Like LoRA, which HF PEFT's FourierFT target mapping copies.
    assert {
        mxft.path_to_str(path) for path, _ in mxft.iter_fourierft_modules(tuned)
    } == {
        "blocks.0.attn.qkv",
        "blocks.0.attn.proj",
        "blocks.1.attn.qkv",
        "blocks.1.attn.proj",
    }
    assert isinstance(tuned.blocks[0].norm1, eqx.nn.LayerNorm)
    assert isinstance(tuned.blocks[0].mlp.fc1, eqx.nn.Linear)


def test_fourierft_deduplicates_conjugate_frequencies(tiny_vision_transformer):
    model = mxft.apply_fourierft(
        tiny_vision_transformer,
        mxft.FourierFTConfig(
            num_coefficients=2,
            frequency_selection="explicit",
            frequency_indices=(1, -1),
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
    )
    module = model.blocks[0].attn.proj

    assert module.frequency_indices.shape == (1,)
    assert module.frequency_selection == "explicit"
    assert module.delta_weight().dtype == module.coefficients_real.dtype


def test_eva_initializes_only_selected_qkv_rows(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    model = mxft.apply_eva_lora(
        tiny_vision_transformer,
        mxft.EVAInitializerConfig(rank_budget=2),
        activation_artifacts={"blocks.0.attn.qkv": jnp.eye(4)},
        target=mxft.TargetSpec(
            tags_any=("attention.q", "attention.v"),
            target_kind="projection_segment",
            max_depth=0,
        ),
        key=jr.key(2),
    )
    module = model.blocks[0].attn.qkv
    assert jnp.allclose(tiny_vision_transformer(x), model(x), atol=1e-6)
    assert module.lora_A.shape == (2, 4)
    assert jnp.all(module.lora_B == 0)
    trained = eqx.tree_at(lambda m: m.lora_B, module, jnp.ones_like(module.lora_B))
    q, k, v = jnp.split(trained.delta_weight(), 3)
    assert jnp.any(q) and jnp.any(v)
    assert not jnp.any(k)


def _svd_artifacts(statistics):
    """Activation-SVD artifacts for both tiny-ViT attention projections."""
    return {
        path: mxft.CalibrationArtifact(
            kind="activation_svd",
            base_checkpoint_hash="base-hash",
            logical_parameter_ids=(path,),
            statistics=statistics,
            sample_count=8,
            data_fingerprint="dataset-a",
            accumulation_dtype="float32",
            distributed_reduction="deterministic_sum",
        )
        for path in ("blocks.0.attn.proj", "blocks.1.attn.proj")
    }


def test_eva_accepts_valid_calibration_artifacts(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    artifacts = _svd_artifacts(jnp.eye(4, dtype=jnp.float32))
    model = mxft.apply_eva_lora(
        tiny_vision_transformer,
        mxft.EVAInitializerConfig(
            rank_budget=4,
            per_layer_min_rank=1,
            calibration=mxft.CalibrationSpec(
                artifact_kind="activation_svd",
                sample_count=8,
                data_fingerprint="dataset-a",
            ),
        ),
        activation_artifacts=artifacts,
        target=mxft.TargetSpec(tags_any=("attention.proj",)),
        key=jr.PRNGKey(22),
    )

    metadata = dict(model.blocks[0].attn.proj.metadata)
    assert jnp.allclose(tiny_vision_transformer(x), model(x), atol=1e-6)
    assert metadata["method"] == "eva"
    assert metadata["calibration_sample_count"] == "8"
    assert metadata["calibration_data_fingerprint"] == "dataset-a"


@pytest.mark.parametrize(
    ("rank_budget", "seed", "expected_ranks"),
    [
        # Equal spectra split an even budget evenly.
        (2, 25, (1, 1)),
        # An odd budget breaks the tie by logical parameter ID.
        (3, 26, (2, 1)),
    ],
    ids=["even-split", "tie-break-by-logical-id"],
)
def test_eva_allocates_rank_from_activation_svd_statistics(
    tiny_vision_transformer, rank_budget, seed, expected_ranks
):
    artifacts = _svd_artifacts(
        {
            "right_singular_vectors": jnp.eye(4, dtype=jnp.float32),
            "singular_values": jnp.asarray([4.0, 3.0, 2.0, 1.0], dtype=jnp.float32),
        }
    )

    model = mxft.apply_eva_lora(
        tiny_vision_transformer,
        mxft.EVAInitializerConfig(
            rank_budget=rank_budget,
            calibration=mxft.CalibrationSpec(artifact_kind="activation_svd"),
        ),
        activation_artifacts=artifacts,
        target=mxft.TargetSpec(tags_any=("attention.proj",)),
        key=jr.PRNGKey(seed),
    )

    assert model.blocks[0].attn.proj.lora_A.shape == (expected_ranks[0], 4)
    assert model.blocks[1].attn.proj.lora_A.shape == (expected_ranks[1], 4)


def test_eva_centers_raw_inputs_and_reuses_centered_directions(tiny_vision_transformer):
    def apply(artifacts):
        return (
            mxft.apply_eva_lora(
                tiny_vision_transformer,
                mxft.EVAInitializerConfig(rank_budget=2, activation_centering=True),
                activation_artifacts=artifacts,
                target=mxft.TargetSpec(tags_any=("attention.proj",)),
                key=jr.key(1),
            )
            .blocks[0]
            .attn.proj.lora_A
        )

    # Constant feature 0 disappears after centering. The remaining columns
    # are orthogonal with singular values 6 and 4.
    features = jnp.array(
        [
            [40, 3, 2, 0],
            [40, -3, 2, 0],
            [40, 3, -2, 0],
            [40, -3, -2, 0],
        ],
        dtype=jnp.bfloat16,
    )
    statistics = {
        "centered": True,
        "right_singular_vectors": jnp.eye(4)[1:3],
        "singular_values": jnp.array([6.0, 4.0]),
    }
    artifacts = _svd_artifacts(statistics)
    assert jnp.array_equal(apply(artifacts), jnp.eye(4)[1:2])
    raw = apply(dict.fromkeys(artifacts, features))
    assert jnp.allclose(jnp.abs(raw), jnp.eye(4)[1:2], atol=1e-6)
    with pytest.raises(ValueError, match="centered"):
        apply(_svd_artifacts({**statistics, "centered": False}))


@pytest.mark.parametrize(
    ("statistics", "match"),
    [
        (jnp.full((2, 4), jnp.nan), "activations.*finite"),
        ({"covariance": jnp.full((4, 4), jnp.inf)}, "covariance.*finite"),
        (
            {"vh": jnp.full((2, 4), jnp.nan), "singular_values": jnp.ones(2)},
            "directions.*finite",
        ),
        ({"vh": jnp.eye(4), "singular_values": jnp.array([1.0, 0.0])}, "SVD shapes"),
        (
            {"vh": jnp.eye(4), "singular_values": jnp.ones(4), "total_variance": 1.0},
            "total_variance",
        ),
        (
            {"covariance": jnp.diag(jnp.array([3.0, 2.0, 1.0, -0.5]))},
            "positive semidefinite",
        ),
        (jnp.ones((2, 3)), "input width"),
        (jnp.ones((1, 4)), "per_layer_min_rank"),
    ],
)
def test_eva_rejects_incompatible_statistics(
    tiny_vision_transformer, statistics, match
):
    with pytest.raises(ValueError, match=match):
        mxft.apply_eva_lora(
            tiny_vision_transformer,
            mxft.EVAInitializerConfig(rank_budget=4, per_layer_min_rank=2),
            activation_artifacts=_svd_artifacts(statistics),
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
            key=jr.key(0),
        )


def test_svd_initializers_restore_explicit_feature_partitions():
    mesh = jax.make_mesh((min(2, jax.device_count()),), ("features",))
    spec = jax.sharding.PartitionSpec(None, "features")
    base = eqx.nn.Linear(4, 4, key=jr.key(0), dtype=jnp.bfloat16)
    with jax.set_mesh(mesh):
        weight = jax.device_put(base.weight, jax.sharding.NamedSharding(mesh, spec))
        model = {"proj": eqx.tree_at(lambda m: m.weight, base, weight)}
        target = mxft.TargetSpec(predicate=mxft.is_linear)
        pissa = eqx.filter_jit(mxft.apply_lora)(
            model, mxft.PiSSAConfig(rank=1, target=target), key=jr.key(1)
        )
        eva = mxft.apply_eva_lora(
            model,
            mxft.EVAInitializerConfig(rank_budget=1),
            activation_artifacts={"proj": weight},
            target=target,
            key=jr.key(2),
        )
        for wrapper in (pissa["proj"], eva["proj"]):
            assert wrapper.lora_A.sharding.spec == spec
            assert wrapper.delta_weight().sharding.spec == spec
            assert jnp.allclose(
                wrapper.base.weight + wrapper.delta_weight(), weight, atol=0.005
            )


def test_eva_skips_targets_it_already_wrapped(tiny_vision_transformer):
    artifacts = {
        "blocks.0.attn.proj": jnp.eye(4, dtype=jnp.float32),
        "blocks.1.attn.proj": jnp.eye(4, dtype=jnp.float32),
    }

    def apply(model):
        return mxft.apply_eva_lora(
            model,
            mxft.EVAInitializerConfig(rank_budget=4, per_layer_min_rank=1),
            activation_artifacts=artifacts,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
            key=jr.PRNGKey(2),
        )

    wrapped = apply(tiny_vision_transformer)

    assert eqx.tree_equal(apply(wrapped), wrapped)


def test_eva_rejects_non_artifact_when_calibration_is_pinned(tiny_vision_transformer):
    artifacts = {
        "blocks.0.attn.proj": jnp.eye(4, dtype=jnp.float32),
        "blocks.1.attn.proj": jnp.eye(4, dtype=jnp.float32),
    }

    with pytest.raises(ValueError, match="CalibrationArtifact"):
        mxft.apply_eva_lora(
            tiny_vision_transformer,
            mxft.EVAInitializerConfig(
                rank_budget=4,
                calibration=mxft.CalibrationSpec(artifact_kind="activation_svd"),
            ),
            activation_artifacts=artifacts,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
            key=jr.PRNGKey(23),
        )


def test_eva_rejects_calibration_fingerprint_mismatch(tiny_vision_transformer):
    artifacts = _svd_artifacts(jnp.eye(4, dtype=jnp.float32))

    with pytest.raises(ValueError, match="data_fingerprint mismatch"):
        mxft.apply_eva_lora(
            tiny_vision_transformer,
            mxft.EVAInitializerConfig(
                rank_budget=4,
                calibration=mxft.CalibrationSpec(
                    artifact_kind="activation_svd",
                    data_fingerprint="dataset-b",
                ),
            ),
            activation_artifacts=artifacts,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
            key=jr.PRNGKey(24),
        )


def test_orthogonal_adapter_identity_trainables_and_merge(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    model = mxft.apply_orthogonal_adapters(
        tiny_vision_transformer,
        mxft.OrthogonalAdapterConfig(
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
    )
    module = model.blocks[0].attn.proj
    skew = module.skew.at[0, 1].set(0.01)
    trained_module = eqx.tree_at(lambda m: m.skew, module, skew)
    trained = eqx.tree_at(lambda m: m.blocks[0].attn.proj, model, trained_module)
    merged = mxft.merge_orthogonal_adapters(trained)
    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(
            mode="peft",
            method_name="orthogonal",
            train_head=False,
        ),
    )

    assert jnp.allclose(tiny_vision_transformer(x), model(x), atol=1e-6)
    assert module.orthogonality_error() < 1e-8
    assert plan.trainable.blocks[0].attn.proj.skew is not None
    assert jnp.allclose(trained(x), merged(x), atol=1e-6)


def test_boft_blockwise_forward_matches_dense_merge(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    model = mxft.apply_orthogonal_adapters(
        tiny_vision_transformer,
        mxft.OrthogonalAdapterConfig(
            parameterization="butterfly_cayley",
            block_size=2,
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
    )
    module = model.blocks[0].attn.proj
    skew = module.skew.at[0, 0, 1].set(0.02)
    trained_module = eqx.tree_at(lambda m: m.skew, module, skew)
    trained = eqx.tree_at(lambda m: m.blocks[0].attn.proj, model, trained_module)
    merged = mxft.merge_orthogonal_adapters(trained)

    assert jnp.allclose(tiny_vision_transformer(x), model(x), atol=1e-6)
    assert jnp.allclose(trained(x), merged(x), atol=1e-6)


def test_boft_adapter_delta_round_trips_with_ordering_metadata(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    model = mxft.apply_orthogonal_adapters(
        tiny_vision_transformer,
        mxft.OrthogonalAdapterConfig(
            parameterization="butterfly_cayley",
            block_size=2,
            num_factors=2,
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
    )
    module = model.blocks[0].attn.proj
    skew = module.skew.at[0, 0, 0, 1].set(0.02)
    skew = skew.at[1, 0, 0, 1].set(0.03)
    trained_module = eqx.tree_at(lambda m: m.skew, module, skew)
    trained = eqx.tree_at(lambda m: m.blocks[0].attn.proj, model, trained_module)
    merged = mxft.merge_orthogonal_adapters(trained)

    bundle = mxft.extract_adapter_delta(trained)
    loaded = mxft.load_adapter_delta(tiny_vision_transformer, bundle)
    entry = next(
        entry
        for entry in bundle.adapter_config["entries"]
        if entry["class"] == "OrthogonalLinear"
    )
    serialization = entry["orthogonal"]["serialization"]

    assert serialization["layout"] == "sparse_butterfly_cayley"
    assert serialization["block_order"] == (0, 1)
    assert serialization["factor_order"] == (0, 1)
    assert serialization["butterfly_permutation"] == ((0, 1, 2, 3), (0, 2, 1, 3))
    assert jnp.allclose(trained(x), loaded(x), atol=1e-6)
    assert jnp.allclose(trained(x), merged(x), atol=1e-6)


@pytest.mark.parametrize(
    ("parameterization", "block_size", "num_factors", "skew_index"),
    (
        ("cayley", None, 1, (0, 1)),
        ("butterfly_cayley", 2, 2, (0, 0, 0, 1)),
    ),
)
def test_orthogonal_adapter_delta_round_trips_from_merged_model(
    tmp_path,
    tiny_vision_transformer,
    parameterization,
    block_size,
    num_factors,
    skew_index,
):
    x = jnp.ones((2, 3))
    model = mxft.apply_orthogonal_adapters(
        tiny_vision_transformer,
        mxft.OrthogonalAdapterConfig(
            parameterization=parameterization,
            block_size=block_size,
            num_factors=num_factors,
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
    )
    module = model.blocks[0].attn.proj
    trained_module = eqx.tree_at(
        lambda m: m.skew,
        module,
        module.skew.at[skew_index].set(0.05),
    )
    trained = eqx.tree_at(lambda m: m.blocks[0].attn.proj, model, trained_module)
    merged = mxft.merge_orthogonal_adapters(trained)

    unmerged_bundle = mxft.save_delta(
        trained,
        tmp_path / "unmerged",
        base_model=tiny_vision_transformer,
        method="adapter",
    )
    merged_bundle = mxft.save_delta(
        merged,
        tmp_path / "merged",
        base_model=tiny_vision_transformer,
        method="adapter",
    )
    loaded = mxft.load_delta(tiny_vision_transformer, tmp_path / "merged")

    assert jnp.allclose(loaded(x), merged(x), atol=1e-6)
    assert not jnp.allclose(loaded(x), tiny_vision_transformer(x), atol=1e-6)
    assert merged_bundle.base_checkpoint_id == unmerged_bundle.base_checkpoint_id
    assert (
        merged_bundle.lineage.base_checkpoint_hash
        == unmerged_bundle.lineage.base_checkpoint_hash
    )
    assert (
        merged_bundle.lineage.base_value_hash == unmerged_bundle.lineage.base_value_hash
    )


def test_boft_requires_explicit_block_size(tiny_vision_transformer):
    with pytest.raises(ValueError, match="block_size"):
        mxft.apply_orthogonal_adapters(
            tiny_vision_transformer,
            mxft.OrthogonalAdapterConfig(
                parameterization="butterfly_cayley",
                target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
            ),
        )


def test_randlora_dense_rank_and_serialized_random_bases(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    model = mxft.apply_randlora(
        tiny_vision_transformer,
        mxft.RandLoRAConfig(
            rank=1,
            basis_count=4,
            alpha=1.0,
            seed=123,
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
        key=jr.PRNGKey(6),
    )
    module = model.blocks[0].attn.proj
    trained_module = eqx.tree_at(
        lambda m: m.basis_scales,
        module,
        jnp.ones_like(module.basis_scales),
    )
    trained = eqx.tree_at(lambda m: m.blocks[0].attn.proj, model, trained_module)
    merged = mxft.merge_randlora(trained)
    bundle = mxft.extract_lora_delta(trained)
    loaded = mxft.load_lora_delta(tiny_vision_transformer, bundle)
    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(
            mode="peft",
            method_name="randlora",
            train_head=False,
        ),
    )
    entry = next(
        entry
        for entry in bundle.adapter_config["entries"]
        if entry["class"] == "RandLoRALinear"
    )

    assert jnp.allclose(tiny_vision_transformer(x), model(x), atol=1e-6)
    assert plan.trainable.blocks[0].attn.proj.basis_scales is not None
    assert plan.trainable.blocks[0].attn.proj.random_A is None
    assert plan.trainable.blocks[0].attn.proj.random_B is None
    assert int(jnp.linalg.matrix_rank(trained_module.delta_weight())) > 1
    assert entry["seed"] == 123
    assert entry["random_A"].shape == (4, 1, 4)
    assert entry["random_B"].shape == (4, 4, 1)
    assert jnp.allclose(trained(x), merged(x), atol=1e-6)
    assert jnp.allclose(trained(x), loaded(x), atol=1e-6)


def test_lora_fa_orthonormal_rows_reject_a_rank_above_the_input_width():
    linear = eqx.nn.Linear(4, 6, key=jr.PRNGKey(0))

    with pytest.raises(ValueError, match="rank <= 4"):
        mxft.apply_lora_fa(
            {"proj": linear},
            mxft.LoRAFAConfig(rank=8, target=mxft.TargetSpec(include=("proj",))),
            key=jr.PRNGKey(1),
        )


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
@jax.default_matmul_precision("highest")
def test_lora_fa_projects_gradients_with_rank_deficient_gaussian_factors(dtype):
    linear = eqx.nn.Linear(4, 6, key=jr.key(0), dtype=dtype)
    module = mxft.apply_lora_fa(
        {"proj": linear},
        mxft.LoRAFAConfig(
            rank=8, A_init="gaussian", target=mxft.TargetSpec(include=("proj",))
        ),
        key=jr.key(1),
    )["proj"]
    x = jnp.arange(4, dtype=dtype)
    grads = eqx.filter_jit(eqx.filter_grad(lambda m: jnp.sum(m(x))))(module)
    # PEFT uses the pseudoinverse of the regularized Gram. Directions in
    # the numerical null space must not produce huge half-precision updates.
    a = np.asarray(module.frozen_A, np.float64)
    gram = a @ a.T + module.gram_ridge * np.eye(8)
    inverse = np.linalg.pinv(gram, hermitian=True, rcond=80 * np.finfo(np.float32).eps)
    projected = np.outer(np.ones(6), a @ np.arange(4)) @ inverse / module.scaling
    assert module.correction_matrix.dtype == jnp.float32
    np.testing.assert_allclose(module.correction_matrix, inverse, atol=1e-5, rtol=2e-5)
    np.testing.assert_allclose(
        np.asarray(grads.lora_fa_B, np.float32),
        projected,
        rtol=float(jnp.finfo(dtype).eps),
        atol=1e-5,
    )


@jax.default_matmul_precision("highest")
def test_lora_fa_dropout_only_changes_the_training_branch_and_survives_reload(tmp_path):
    base = eqx.nn.Linear(8, 6, key=jr.key(0))
    model = mxft.apply_lora_fa(
        base,
        mxft.LoRAFAConfig(
            rank=3, dropout=0.5, target=mxft.TargetSpec(include=("weight",))
        ),
        key=jr.key(1),
    )
    model = eqx.tree_at(lambda m: m.lora_fa_B, model, jnp.ones((6, 3)))
    mxft.save_delta(model, tmp_path / "adapter", base_model=base)
    restored = mxft.load_delta(base, tmp_path / "adapter")
    x = jnp.arange(8, dtype=jnp.float32)
    key = jr.key(2)
    dropped = jnp.where(jr.bernoulli(key, 0.5, x.shape), x * 2, 0)
    for layer in (model, restored):
        np.testing.assert_allclose(
            layer(x, key=key), base(x) + layer.delta_weight() @ dropped, rtol=1e-5
        )
        np.testing.assert_allclose(
            layer(x, inference=True), base(x) + layer.delta_weight() @ x, rtol=1e-5
        )
