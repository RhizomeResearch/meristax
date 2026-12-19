"""Fine-tuning strategy inventories shared by integration tests."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any

import jax
import jax.random as jr

import meristax.training as mxt
from cases.model_cases import MODEL_CASES, ModelInvocation


def build_model_invocation(name: str, key: jax.Array) -> ModelInvocation:
    return next(case for case in MODEL_CASES if case.registry_name == name).build(key)


@cache
def shared_model_invocation(name: str, seed: int) -> ModelInvocation:
    """Build a model case once per process.

    Invocations hold immutable PyTrees, so tests can share them, and building
    the larger cases costs more than most of the tests that use them.
    """
    return build_model_invocation(name, jr.PRNGKey(seed))


def _identity(model: Any, key: jax.Array) -> Any:
    del key
    return model


def _scale_shift(model: Any, key: jax.Array) -> Any:
    del key
    return mxt.apply_scale_shift(
        model,
        mxt.ScaleShiftConfig(
            target=mxt.TargetSpec(tags_any=("norm",)),
            train_head=False,
        ),
    )


def _lora(model: Any, key: jax.Array) -> Any:
    return mxt.apply_lora(
        model,
        mxt.LoRAConfig(
            rank=2,
            target=mxt.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=key,
    )


def _lora_encoder_and_detector(model: Any, key: jax.Array) -> Any:
    return mxt.apply_lora(
        model,
        mxt.LoRAConfig(
            rank=2,
            target=mxt.TargetSpec(
                tags_any=(
                    "attention.q",
                    "attention.k",
                    "attention.v",
                    "attention.proj",
                ),
                exclude=("interactive", "tracker"),
            ),
        ),
        key=key,
    )


@dataclass(frozen=True)
class TrainingModeCase:
    mode: str
    model_name: str
    spec: mxt.TrainableSpec
    adapt: Callable[[Any, jax.Array], Any] = _identity


TRAINING_MODE_CASES = (
    TrainingModeCase(
        "frozen", "text_transformer_encoder", mxt.TrainableSpec(mode="frozen")
    ),
    TrainingModeCase("head", "tabpfn", mxt.TrainableSpec(mode="head")),
    TrainingModeCase("head_plus_norm", "ast", mxt.TrainableSpec(mode="head_plus_norm")),
    TrainingModeCase(
        "norm",
        "text_transformer_encoder",
        mxt.TrainableSpec(mode="norm", train_head=False),
    ),
    TrainingModeCase(
        "bias", "convnext", mxt.TrainableSpec(mode="bias", train_head=False)
    ),
    TrainingModeCase(
        "scale_shift",
        "vit",
        mxt.TrainableSpec(mode="scale_shift", train_head=False),
        _scale_shift,
    ),
    TrainingModeCase(
        "partial",
        "convnext",
        mxt.TrainableSpec(mode="partial", depth_range=(0, 1), train_head=False),
    ),
    TrainingModeCase(
        "surgical",
        "ast",
        mxt.TrainableSpec(mode="surgical", method_name="input", train_head=False),
    ),
    TrainingModeCase("full", "t0", mxt.TrainableSpec(mode="full")),
    TrainingModeCase(
        "peft",
        "vit",
        mxt.TrainableSpec(mode="peft", method_name="lora", train_head=False),
        _lora,
    ),
    TrainingModeCase("head", "sam3", mxt.TrainableSpec(mode="head")),
    TrainingModeCase(
        "peft",
        "sam3",
        mxt.TrainableSpec(mode="peft", method_name="lora", train_head=False),
        _lora_encoder_and_detector,
    ),
)


@dataclass(frozen=True)
class PEFTCase:
    config_type: type[Any]
    config: Any
    apply: Callable[[Any, Any, jax.Array], Any]


def _with_key(function):
    return lambda model, config, key: function(model, config, key=key)


def _without_key(function):
    return lambda model, config, key: function(model, config)


PEFT_CASES = (
    PEFTCase(mxt.LoRAConfig, mxt.LoRAConfig(rank=2), _with_key(mxt.apply_lora)),
    PEFTCase(mxt.DoRAConfig, mxt.DoRAConfig(rank=2), _with_key(mxt.apply_dora)),
    PEFTCase(
        mxt.AdapterConfig,
        mxt.AdapterConfig(bottleneck=2),
        _with_key(mxt.apply_adapters),
    ),
    PEFTCase(
        mxt.OrthogonalAdapterConfig,
        mxt.OrthogonalAdapterConfig(),
        _without_key(mxt.apply_orthogonal_adapters),
    ),
    PEFTCase(
        mxt.FourierFTConfig,
        mxt.FourierFTConfig(
            num_coefficients=4,
            target=mxt.TargetSpec(tags_any=("attention.proj",)),
        ),
        _with_key(mxt.apply_fourierft),
    ),
    PEFTCase(
        mxt.PromptConfig,
        mxt.PromptConfig(num_tokens=2),
        _with_key(mxt.apply_prompts),
    ),
    PEFTCase(
        mxt.PrefixConfig,
        mxt.PrefixConfig(num_prefix_tokens=2, prefix_projection=False),
        _with_key(mxt.apply_prefixes),
    ),
    PEFTCase(
        mxt.ScaleShiftConfig,
        mxt.ScaleShiftConfig(target=mxt.TargetSpec(tags_any=("norm",))),
        _without_key(mxt.apply_scale_shift),
    ),
    PEFTCase(mxt.IA3Config, mxt.IA3Config(), _without_key(mxt.apply_ia3)),
    PEFTCase(mxt.VeRAConfig, mxt.VeRAConfig(rank=2), _with_key(mxt.apply_vera)),
)
