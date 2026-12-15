"""Models with cheap random values instead of their own initialization."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from cases.model_cases import MODEL_CASES


def normal(*shape: int, seed: int = 0) -> jax.Array:
    """Draw with NumPy, because JAX compiles a slow program for each new shape."""
    return jnp.asarray(np.random.default_rng(seed).normal(size=shape), jnp.float32)


def random_module[M](
    build: Callable[..., M], *, scale: float = 0.5, seed: int = 0
) -> M:
    """Return ``build(key=...)`` with normal values of standard deviation *scale*.

    Running the initializers of a module compiles many small programs, which takes much
    longer than a forward pass. All arrays are replaced, also those that *build* does not
    draw at random, such as the scales of norms.
    """
    rng = np.random.default_rng(seed)

    def _fill(leaf: Any) -> Any:
        if not isinstance(leaf, jax.ShapeDtypeStruct):
            return leaf
        if jnp.issubdtype(leaf.dtype, jnp.inexact):
            return jnp.asarray(rng.normal(size=leaf.shape, scale=scale), leaf.dtype)
        # Masks keep every token.
        return jnp.full(leaf.shape, leaf.dtype == jnp.bool_, leaf.dtype)

    structs = eqx.filter_eval_shape(lambda key: build(key=key), jr.key(0))
    return jax.tree.map(_fill, structs)


def random_model_case(
    name: str,
) -> tuple[eqx.Module, Callable[..., Any], tuple[jax.Array, ...]]:
    """Return a tiny model, a function that calls it on one example, and an example."""
    [case] = [case for case in MODEL_CASES if case.registry_name == name]
    settings = []

    def _build(key: jax.Array) -> tuple[Any, tuple[Any, ...]]:
        invocation = case.build(key)
        settings[:] = [invocation.spec.endpoint, invocation.kwargs]
        return invocation.model, invocation.args

    model, args = random_module(_build)
    [endpoint, kwargs] = settings

    def call(model: eqx.Module, *args: Any) -> Any:
        return getattr(model, endpoint)(*args, **kwargs, inference=True, key=None)

    return model, call, args
