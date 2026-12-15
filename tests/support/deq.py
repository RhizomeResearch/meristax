"""Small deep equilibrium blocks."""

from __future__ import annotations

from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from meristax.core.implicit import DEQBlock, get_injector, get_stabilizer, get_strategy
from support.random_models import random_module


class DEQStep(eqx.Module):
    """Cell step ``h -> proj(norm(h))``."""

    norm: eqx.Module
    proj: eqx.nn.Linear

    def __call__(self, h: jax.Array, *, key: Any = None, inference: Any = None) -> Any:
        return self.proj(self.norm(h))


def deq_block(step: DEQStep, *, max_steps: int, tol: float = 1e-6) -> DEQBlock:
    """Solve ``z = step(z + x)``."""
    return DEQBlock(
        channels=step.proj.in_features,
        depth=1,
        module=lambda key: step,
        module_kwargs={},
        injector=get_injector("add")(),
        stabilizer=get_stabilizer("identity")(),
        strategy=get_strategy("entry")(),
        max_steps=max_steps,
        tol=tol,
        key=jax.random.key(0),
    )


def affine_deq(*, gain: float, max_steps: int, tol: float = 1e-6) -> DEQBlock:
    """Solve ``z = gain * (z + x)`` for 4 features, so ``z = gain * x / (1 - gain)``."""
    proj = random_module(partial(eqx.nn.Linear, 4, 4, use_bias=False))
    proj = eqx.tree_at(lambda m: m.weight, proj, gain * jnp.eye(4))
    return deq_block(DEQStep(eqx.nn.Identity(), proj), max_steps=max_steps, tol=tol)
