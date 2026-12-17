"""Apply vector modules over arrays of any rank.

Layers a model calls on vectors, such as linear projections, can be replaced
after construction, for instance by fine-tuning wrappers with dropout. A
replacement that needs the forward pass's PRNG key and mode sets a truthy
``_needs_key`` attribute; it is then called as
``module(v, key=k, inference=inference)`` with one key per vector. Every other
module is called exactly as before, so models without such layers trace the
same program.
"""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from .._prng import site_key


def _call_vector_module(
    module: Any,
    x: jax.Array,
    *,
    key: Any = None,
    inference: bool | None = None,
) -> jax.Array:
    """Call a 1D vector module, passing key and mode only when it needs them."""
    if _needs_key(module):
        return module(x, key=key, inference=inference)
    return module(x)


def _unwrap_layer(module: Any) -> Any:
    """Find the underlying projection through PEFT and resolution wrappers."""
    current = module
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "base"):
            current = current.base
        elif hasattr(current, "layer"):
            current = current.layer
        else:
            break
    return current


def _layer_compute_dtype(module: Any) -> jnp.dtype:
    """Return the logical compute dtype of a linear/conv module or wrapper."""
    from .._quantize import logical_weight_dtype

    current = _unwrap_layer(module)
    if not hasattr(current, "weight"):
        raise TypeError(
            f"Cannot infer compute dtype from {type(module).__name__}: "
            f"unwrapped {type(current).__name__} has no 'weight' attribute."
        )
    return logical_weight_dtype(current.weight)


def wants_batched_dispatch(module: Any) -> bool:
    """Return whether *module* opts into receiving full ND tensors via ``_call_batched``."""
    return hasattr(module, "_call_batched") and bool(
        getattr(module, "_is_batched_dispatch", True)
    )


def _apply_linear(
    module: eqx.Module,
    x: jax.Array,
    *,
    key: Any = None,
    inference: bool | None = None,
    site: int | None = 0,
) -> jax.Array:
    """Apply a vector module to every vector along the last axis of *x*.

    *key* is the calling method's own key, and *site* numbers the call within
    that method (see :func:`meristax.core._prng.site_key`).
    """

    if wants_batched_dispatch(module):
        return module._call_batched(  # type: ignore[attr-defined]
            x,
            key=key,
            inference=inference,
            site=site,
            flatten_leading=False,
        )

    if not _needs_key(module):
        apply = module
        for _ in range(x.ndim - 1):
            apply = jax.vmap(apply)
        return apply(x)
    return _apply_keyed(module, x, key=key, inference=inference, site=site)


def _apply_module_last_dim(
    module: eqx.Module,
    x: jax.Array,
    *,
    key: Any = None,
    inference: bool | None = None,
    site: int | None = 0,
) -> jax.Array:
    """Apply a vector module independently over every leading dimension.

    Like :func:`_apply_linear`, but flattening the leading axes into one, which
    lowers to a different program for inputs that are not matrices.
    """

    if wants_batched_dispatch(module):
        return module._call_batched(  # type: ignore[attr-defined]
            x,
            key=key,
            inference=inference,
            site=site,
            flatten_leading=True,
        )

    if not _needs_key(module):
        leading_shape = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1])
        output = jax.vmap(module)(flat)
        return output.reshape(*leading_shape, output.shape[-1])
    return _apply_keyed(module, x, key=key, inference=inference, site=site)


def _apply_layers(
    module: eqx.Module,
    x: jax.Array,
    *,
    key: Any = None,
    inference: bool | None = None,
) -> jax.Array:
    """Apply *module* over the last axis of *x*, an ``eqx.nn.Sequential`` layer
    by layer, layer *i* at site *i* of *key*.

    ``eqx.nn.Sequential`` would call its layers without the key and mode that
    a replaced layer (a fine-tuning wrapper with dropout) needs.
    """

    layers = module.layers if isinstance(module, eqx.nn.Sequential) else (module,)
    for site, layer in enumerate(layers):
        x = _apply_linear(layer, x, key=key, inference=inference, site=site)
    return x


def _needs_key(module: Any) -> bool:
    return bool(getattr(module, "_needs_key", False))


def _apply_keyed(
    module: eqx.Module,
    x: jax.Array,
    *,
    key: Any,
    inference: bool | None,
    site: int | None,
) -> jax.Array:
    flat = x.reshape(-1, x.shape[-1])
    if inference is True or key is None:
        # Without a key the module decides: dropout outside inference raises.
        output = jax.vmap(lambda v: module(v, inference=inference))(flat)
    else:
        keys = jr.split(site_key(key, site, inference=inference), flat.shape[0])
        output = jax.vmap(lambda v, k: module(v, key=k, inference=inference))(
            flat, keys
        )
    return output.reshape(*x.shape[:-1], output.shape[-1])
