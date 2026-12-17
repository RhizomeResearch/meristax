import equinox as eqx

from meristax.core.layers._registry import _resolve_from_registries, make_register

_LAYER_REGISTRY: dict[str, type[eqx.Module]] = {}

register_layer = make_register(_LAYER_REGISTRY)


def _valid_mask_kwargs(layer, valid_mask):
    """Keep the original call signature for custom layers without mask support."""
    if valid_mask is not None and getattr(layer, "_accepts_valid_mask", False):
        return {"valid_mask": valid_mask}
    return {}


def get_layer(module: str | type[eqx.Module]) -> type[eqx.Module]:
    """Resolve a time-series layer, falling back to shared core layers."""
    if not isinstance(module, str):
        return module

    from meristax.core.layers.generic import _core_layer_registries

    return _resolve_from_registries(
        module,
        (("time-series", _LAYER_REGISTRY), *_core_layer_registries()),
        scope="time-series layer",
        collision_policy="first",
    )
