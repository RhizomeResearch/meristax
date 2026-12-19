"""Pytest fixtures for fine-tuning tests.

Models are immutable PyTrees, so each worker builds every fixture model once.
"""

from __future__ import annotations

import jax.random as jr
import pytest

from training.fixtures import (
    DeclaredFlatGraphModel,
    FlatGraphModel,
    TinyASTLikeEncoder,
    TinyConvNeXtLike,
    TinyLinearMLP,
    TinyTextEncoder,
    TinyVisionTransformer,
)


@pytest.fixture(scope="session")
def training_key():
    return jr.PRNGKey(0)


@pytest.fixture(scope="session")
def flat_graph_model(training_key):
    return FlatGraphModel(key=training_key)


@pytest.fixture(scope="session")
def declared_flat_graph_model(training_key):
    return DeclaredFlatGraphModel(key=training_key)


@pytest.fixture(scope="session")
def tiny_ast_like_encoder(training_key):
    return TinyASTLikeEncoder(key=training_key)


@pytest.fixture(scope="session")
def tiny_convnext_like(training_key):
    return TinyConvNeXtLike(key=training_key)


@pytest.fixture(scope="session")
def tiny_linear_mlp(training_key):
    return TinyLinearMLP(key=training_key)


@pytest.fixture(scope="session")
def tiny_text_encoder(training_key):
    return TinyTextEncoder(key=training_key)


@pytest.fixture(scope="session")
def tiny_vision_transformer(training_key):
    return TinyVisionTransformer(key=training_key)
