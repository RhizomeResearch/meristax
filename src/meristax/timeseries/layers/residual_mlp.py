# Adapted from tfc-t0 and modified for JAX/Equinox; see NOTICE.
from typing import ClassVar

import equinox as eqx
import jax.random as jr

from meristax.core.layers import Mlp
from meristax.core.layers._apply import _apply_linear

from .registry import register_layer


@register_layer()
class ResidualMlp(eqx.Module):
    """Residual projection backed by Meristax's shared MLP."""

    _accepts_valid_mask: ClassVar[bool] = True
    mlp: Mlp
    residual_layer: eqx.nn.Linear

    def __init__(self, in_features, hidden_features, out_features, *, key):
        key1, key2 = jr.split(key)
        self.mlp = Mlp(
            in_features,
            hidden_dim=hidden_features,
            out_dim=out_features,
            act_layer="relu",
            dropout_rate=0.0,
            key=key1,
        )
        self.residual_layer = eqx.nn.Linear(in_features, out_features, key=key2)

    def __call__(self, x, *, key, inference=None, valid_mask=None):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        flat_valid = None if valid_mask is None else valid_mask.reshape(-1, 1)
        out = self.mlp(flat, key=key, inference=inference, valid_mask=flat_valid)
        # The MLP uses sites 0 and 1 of the same key.
        out += _apply_linear(
            self.residual_layer,
            flat,
            key=key,
            inference=inference,
            site=2,
            valid_mask=flat_valid,
        )
        return out.reshape(*shape[:-1], -1)
