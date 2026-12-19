"""Behavior matrix for the private fine-tuning serialization codecs."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import get_args

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.training as mxt
from meristax.training import serialization
from meristax.training._serialization_codecs import build_codec_registry
from meristax.training.peft import PEFTConfig
from meristax.training.peft.lora import architecture_hash
from support.pathlike import FsPath

METHODS = (
    "lora",
    "dora",
    "adapter",
    "prompt",
    "prefix",
    "scale_shift",
    "ia3",
    "vera",
)


def _apply_method(method, base_model):
    target = mxt.TargetSpec(tags_any=("attention.proj",))
    if method == "lora":
        return mxt.apply_lora(
            base_model,
            mxt.LoRAConfig(rank=2, alpha=4.0, target=target),
            key=jr.PRNGKey(0),
        )
    if method == "dora":
        return mxt.apply_dora(
            base_model,
            mxt.DoRAConfig(rank=2, alpha=4.0, target=target),
            key=jr.PRNGKey(0),
        )
    if method == "adapter":
        return mxt.apply_adapters(
            base_model,
            mxt.AdapterConfig(bottleneck=2),
            key=jr.PRNGKey(0),
        )
    if method == "prompt":
        return mxt.apply_prompts(
            base_model,
            mxt.PromptConfig(num_tokens=2),
            key=jr.PRNGKey(0),
        )
    if method == "prefix":
        return mxt.apply_prefixes(
            base_model,
            mxt.PrefixConfig(num_prefix_tokens=2),
            key=jr.PRNGKey(0),
        )
    if method == "scale_shift":
        return mxt.apply_scale_shift(
            base_model,
            mxt.ScaleShiftConfig(
                target=mxt.TargetSpec(include=("*.norm",)),
            ),
        )
    if method == "ia3":
        return mxt.apply_ia3(base_model, mxt.IA3Config(target=target))
    if method == "vera":
        return mxt.apply_vera(
            base_model,
            mxt.VeRAConfig(rank=2, target=target),
            key=jr.PRNGKey(0),
        )
    raise AssertionError(f"Missing test factory for {method!r}.")


def test_codec_registry_is_closed_complete_and_config_aligned():
    assert tuple(serialization._CODECS) == METHODS
    assert {
        config_type
        for codec in serialization._CODECS.values()
        for config_type in codec.config_types
    } == set(get_args(PEFTConfig))

    codec = serialization._CODECS["lora"]
    with pytest.raises(ValueError, match="Duplicate delta codec method 'lora'"):
        build_codec_registry((codec, replace(codec, extract=codec.extract)))
    with pytest.raises(TypeError):
        serialization._CODECS["other"] = codec


def test_unsupported_method_errors_remain_stable(
    tmp_path,
    tiny_vision_transformer,
):
    with pytest.raises(
        ValueError,
        match=(
            "^Unsupported delta method 'other'; currently 'lora', 'dora', "
            "'adapter', 'prompt', 'prefix', 'scale_shift', 'ia3', or 'vera'\\.$"
        ),
    ):
        mxt.save_delta(tiny_vision_transformer, tmp_path / "bad", method="other")

    bundle = mxt.FineTuneBundle(method="other", schema_version=1)
    with pytest.raises(
        mxt.FineTuneBundleError,
        match="^Unsupported delta method 'other'\\.$",
    ):
        mxt.load_delta(tiny_vision_transformer, bundle)


@pytest.mark.parametrize(
    ("method", "mergeable"),
    (
        ("lora", True),
        ("dora", True),
        ("adapter", False),
        ("prompt", False),
        ("prefix", False),
        ("scale_shift", True),
        ("ia3", True),
        ("vera", True),
    ),
)
def test_codec_schema1_roundtrip_behavior_matrix(
    method,
    mergeable,
    tmp_path,
    tiny_vision_transformer,
):
    model = _apply_method(method, tiny_vision_transformer)
    codec = serialization._CODECS[method]

    extracted = codec.extract(model)
    stripped = codec.strip_to_base(model)
    assert extracted.method == method
    assert extracted.schema_version == 1
    assert extracted.architecture_hash == architecture_hash(stripped)
    assert codec.can_infer_exact_base_checkpoint(model) is True
    assert codec.is_mergeable(extracted) is mergeable
    assert codec.is_merged(extracted) is False
    entries = extracted.adapter_config.get("entries", ())
    if entries:
        changed_entries = [dict(entry) for entry in entries]
        changed_entries[0]["merged"] = True
        changed_entries[0]["mergeable"] = False
        changed = replace(
            extracted,
            adapter_config={**extracted.adapter_config, "entries": changed_entries},
        )
        assert codec.is_merged(changed) is True
        assert codec.is_mergeable(changed) is (method == "dora")

    path = tmp_path / method
    adapters_only = mxt.TrainableSpec(mode="peft", method_name=method, train_head=False)
    saved = mxt.save_delta(model, path, spec=adapters_only, method=method)
    loaded_bundle = mxt.load_finetune_bundle(path)
    loaded_model = mxt.load_delta(tiny_vision_transformer, path)

    assert saved.schema_version == 1
    assert saved.base_checkpoint_id == serialization._checkpoint_hash(stripped)
    assert loaded_bundle.method == method
    assert loaded_bundle.schema_version == 1
    assert codec.extract(loaded_model).method == method
    assert jnp.allclose(
        loaded_model(jnp.ones((2, 3))),
        model(jnp.ones((2, 3))),
        atol=1e-6,
    )

    document = json.loads((path / "adapter_config.json").read_text())
    assert document["format"] == "meristax.training.bundle"
    assert document["format_version"] == 1
    assert document["method"] == method
    assert document["schema_version"] == 1


@pytest.mark.parametrize("method", METHODS)
def test_save_delta_with_base_model_and_no_spec_roundtrips_every_method(
    method,
    tmp_path,
    tiny_vision_transformer,
):
    adapted = _apply_method(method, tiny_vision_transformer)
    plan = mxt.prepare_training(
        adapted,
        trainable=mxt.TrainableSpec(mode="peft", method_name=method, train_head=False),
    )
    x = jnp.ones((2, 3))

    def loss(trainable):
        return jnp.sum(plan.combine(trainable)(x) ** 2)

    # A real optimizer step leaves caches derived from adapter parameters (such
    # as PrefixAttention.state) stale in the stored tree; they must not be
    # reported as unselected base-leaf changes.
    grads = jax.grad(loss)(plan.trainable)
    trained = plan.combine(
        jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, plan.trainable, grads)
    )
    path = tmp_path / method

    mxt.save_delta(trained, path, base_model=tiny_vision_transformer, method=method)
    loaded = mxt.load_delta(tiny_vision_transformer, path)

    assert jnp.allclose(loaded(x), trained(x), atol=1e-6)


def test_save_delta_accepts_os_pathlike(tmp_path, tiny_vision_transformer):
    model = _apply_method("lora", tiny_vision_transformer)
    path = tmp_path / "lora"

    mxt.save_delta(model, FsPath(path), base_model=tiny_vision_transformer)
    loaded = mxt.load_finetune_bundle(FsPath(path))

    assert (path / "adapter_config.json").is_file()
    assert loaded.method == "lora"


@pytest.mark.parametrize("method", METHODS)
def test_codec_malformed_entry_error_matrix(method, tiny_vision_transformer):
    model = _apply_method(method, tiny_vision_transformer)
    codec = serialization._CODECS[method]
    bundle = codec.extract(model)
    adapter_config = dict(bundle.adapter_config)
    if method == "prompt":
        del adapter_config["prompts"]
        expected_error = KeyError
        expected_message = "prompts"
    elif method == "prefix":
        del adapter_config["prefixes"]
        expected_error = KeyError
        expected_message = "prefixes"
    else:
        entries = [dict(entry) for entry in adapter_config["entries"]]
        entries[0]["path"] = "missing.path"
        adapter_config["entries"] = entries
        expected_error = mxt.FineTuneBundleError
        expected_message = "no matching leaf"
    malformed = replace(bundle, adapter_config=adapter_config)

    with pytest.raises(expected_error, match=expected_message):
        codec.load(tiny_vision_transformer, malformed)


def test_lora_codec_preserves_inexact_base_checkpoint_rule(
    tmp_path,
    tiny_vision_transformer,
):
    model = mxt.apply_lora(
        tiny_vision_transformer,
        mxt.PiSSAConfig(
            rank=2,
            target=mxt.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
        key=jr.PRNGKey(0),
    )
    codec = serialization._CODECS["lora"]

    assert codec.can_infer_exact_base_checkpoint(model) is False
    bundle = mxt.save_delta(
        model,
        tmp_path / "pissa",
        spec=mxt.TrainableSpec(mode="peft", train_head=False),
    )
    assert bundle.base_checkpoint_id is None


FEATURE_SPECS = (
    mxt.FeatureSpec("features", "BNC", "all", None, normalize="none"),
    mxt.FeatureSpec("forward_features", "BNC", "all", "native", normalize="l2"),
    mxt.FeatureSpec("features", "BNC", "all", "cls", normalize="standardize"),
    mxt.FeatureSpec("features", "BNC", "all", "cls_patch_mean"),
    mxt.FeatureSpec("features", "BCHW", "all", "global_avg"),
    mxt.FeatureSpec(
        "features",
        "BTC",
        "all",
        "mean_token",
        mask_field="padding_mask",
        preprocessing_fingerprint="sha256:preprocessing",
    ),
    mxt.FeatureSpec(
        "features", "BNC", "patches", "mean_patch", exclude_prompt_tokens=False
    ),
    mxt.FeatureSpec("features", "BCT", "frames", "mean_frame"),
    mxt.FeatureSpec("features", "BTC", "all", "attention"),
    mxt.FeatureSpec("features", "BCHW", "all", "gem"),
    mxt.FeatureSpec("features", "BTC", "all", "last_token", mask_field="padding_mask"),
    mxt.FeatureSpec("features", "BTC", "cls", None),
    mxt.FeatureSpec(
        "features",
        "BTC",
        "last_valid",
        None,
        mask_field="padding_mask",
        layer_aggregation={"method": "last"},
    ),
    mxt.FeatureSpec(
        "intermediate_features",
        "BTC",
        "all",
        "mean_token",
        layer_aggregation={"method": "mean"},
    ),
    mxt.FeatureSpec(
        "intermediate_features",
        "BC",
        "all",
        None,
        layer_aggregation={"method": "concat"},
    ),
    mxt.FeatureSpec(
        "intermediate_features",
        "BNC",
        "patches",
        None,
        layer_aggregation={"method": "separate"},
        endpoint_options={"indices": (2, 5, 8, 11), "apply_norm": True},
        return_metadata=True,
    ),
)


@pytest.mark.parametrize("feature_spec", FEATURE_SPECS)
def test_feature_spec_codec_roundtrips_supported_contract(feature_spec, tmp_path):
    path = tmp_path / "feature-spec"
    bundle = mxt.FineTuneBundle(method="lora", feature_spec=feature_spec)

    mxt.save_finetune_bundle(path, bundle)
    loaded = mxt.load_finetune_bundle(path)

    document = json.loads((path / "adapter_config.json").read_text())
    assert document["feature_spec"]["codec"] == "meristax.training.FeatureSpec"
    assert document["feature_spec"]["version"] == 2
    assert loaded.feature_spec == feature_spec


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda payload: payload.update(version=999), "codec version"),
        (lambda payload: payload["value"].update(unknown=True), "unknown"),
        (
            lambda payload: payload["value"].update(output_layout="BXYZ"),
            "output_layout",
        ),
    ),
)
def test_feature_spec_codec_rejects_unknown_versions_fields_and_values(
    mutation, message
):
    payload = serialization._feature_spec_to_payload(FEATURE_SPECS[0])
    mutation(payload)

    with pytest.raises(mxt.FineTuneBundleError, match=message):
        serialization._feature_spec_from_payload(payload)


def test_save_delta_carries_feature_spec_and_preprocessing_lineage(
    tmp_path, tiny_vision_transformer
):
    model = mxt.apply_lora(
        tiny_vision_transformer,
        mxt.LoRAConfig(
            rank=2,
            target=mxt.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    feature_spec = mxt.FeatureSpec(
        "features",
        "BNC",
        "all",
        "cls",
        preprocessing_fingerprint="sha256:preprocessing",
    )

    saved = mxt.save_delta(
        model,
        tmp_path / "with-feature-spec",
        base_model=tiny_vision_transformer,
        feature_spec=feature_spec,
    )
    loaded = mxt.load_finetune_bundle(tmp_path / "with-feature-spec")

    assert saved.feature_spec == feature_spec
    assert loaded.feature_spec == feature_spec
    assert loaded.lineage.preprocessing_fingerprint == "sha256:preprocessing"


def test_feature_spec_codec_rejects_lineage_fingerprint_mismatch(tmp_path):
    feature_spec = mxt.FeatureSpec(
        "features",
        "BC",
        "all",
        None,
        preprocessing_fingerprint="sha256:features",
    )
    bundle = mxt.FineTuneBundle(
        method="lora",
        feature_spec=feature_spec,
        lineage=mxt.ModelLineage(preprocessing_fingerprint="sha256:lineage"),
    )

    with pytest.raises(mxt.FineTuneBundleError, match="bundle lineage"):
        mxt.save_finetune_bundle(tmp_path / "mismatch", bundle)
