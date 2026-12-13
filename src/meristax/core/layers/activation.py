from collections.abc import Callable
from functools import partial
from typing import Any

import equinox as eqx
import jax

from meristax.core.ops import softmax

_ACT_REGISTRY: dict[str, Callable] = {}
_ONE_SIDED_ACTS: set[Callable] = set()

_BUILTIN_ONE_SIDED_ACTS: frozenset[Callable] = frozenset(
    {
        softmax,
        jax.nn.relu,
        jax.nn.relu6,
        jax.nn.gelu,
        jax.nn.silu,
        jax.nn.swish,
        jax.nn.elu,
        jax.nn.celu,
        jax.nn.selu,
        jax.nn.softplus,
        jax.nn.hard_swish,
        jax.nn.sigmoid,
        jax.nn.hard_sigmoid,
    }
)


def register_act(
    name: str | None = None,
    force: bool = False,
    *,
    one_sided: bool = False,
) -> Callable[[Callable], Callable]:
    """Decorator to dynamically register new activation functions.

    Why collision checking: Prevents third-party extensions from silently
    overwriting core activations, which can silently change model behavior.

    Args:
        name: Registry key. Defaults to the lowercase function name.
        force: If True, allow overwriting an existing entry. Default False.
        one_sided: If True, mark the activation output as bounded below (non-negative
            or nearly one-sided) so ``asymmetry="auto"`` can assign unsigned asymmetric
            integer quantization to the immediately following projection input.
    """

    def decorator(fn: Callable) -> Callable:
        fn_name = getattr(fn, "__name__", fn.__class__.__name__)
        registry_name = name.lower() if name else fn_name.lower()

        if registry_name in _ACT_REGISTRY and not force:
            raise ValueError(
                f"Cannot register '{registry_name}'. It is already registered "
                f"to {_ACT_REGISTRY[registry_name]}."
            )

        _ACT_REGISTRY[registry_name] = fn
        if one_sided:
            _ONE_SIDED_ACTS.add(fn)
        else:
            _ONE_SIDED_ACTS.discard(fn)
        return fn

    return decorator


def is_one_sided_activation(fn: Callable) -> bool:
    """Return whether *fn* produces a bounded-below (one-sided) distribution."""
    current: Any = fn
    alpha: float | None = None
    alpha_seen = False
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, eqx.nn.Lambda):
            current = current.fn
        elif isinstance(current, partial):
            if not alpha_seen and current.keywords and "alpha" in current.keywords:
                alpha_seen = True
                raw_alpha = current.keywords["alpha"]
                if isinstance(raw_alpha, (int, float)) and not isinstance(
                    raw_alpha, bool
                ):
                    alpha = float(raw_alpha)
            current = current.func
        else:
            break
    if current in (jax.nn.elu, jax.nn.celu) and alpha is not None and alpha > 1.0:
        return False
    try:
        return current in _ONE_SIDED_ACTS or current in _BUILTIN_ONE_SIDED_ACTS
    except TypeError:
        return False


def get_act(activation: str | Callable) -> Callable:
    """Get an activation function from its registered name.

    This is necessary because configs have to be stringified and stored as
    json files to allow (de)serialization.
    """
    if not isinstance(activation, str):
        return activation

    activation_lower = activation.lower()
    if activation_lower not in _ACT_REGISTRY:
        raise ValueError(
            f"Got an unknown activation string: '{activation}'. "
            f"Available activations: {list(_ACT_REGISTRY.keys())}"
        )

    return _ACT_REGISTRY[activation_lower]


# Register built-in JAX activations; these cannot be decorated, so we insert directly.
# Collision checking is skipped here; these are canonical names owned by this module.
_ACT_REGISTRY["relu"] = jax.nn.relu
_ACT_REGISTRY["gelu"] = jax.nn.gelu
_ACT_REGISTRY["exactgelu"] = partial(jax.nn.gelu, approximate=False)
_ACT_REGISTRY["silu"] = jax.nn.silu
_ACT_REGISTRY["elu"] = jax.nn.elu
_ACT_REGISTRY["sigmoid"] = jax.nn.sigmoid
_ACT_REGISTRY["hard_sigmoid"] = jax.nn.hard_sigmoid
_ACT_REGISTRY["hard_swish"] = jax.nn.hard_swish
_ACT_REGISTRY["softmax"] = softmax
_ACT_REGISTRY["relu6"] = jax.nn.relu6
