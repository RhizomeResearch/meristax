"""Content identity for frozen vision-encoder parameters."""

from __future__ import annotations

import hashlib
import json

import equinox as eqx
import jax
import jax.tree_util as jtu
import numpy as np

from meristax.core._quantize import (
    canonical_compute_descriptor,
    canonical_quantized_bytes,
    clear_compute_keys,
    is_activation_quantizer,
    is_compute_layer,
    is_quantized_weight,
)
from meristax.core.paths import computed_value_settings


def encoder_array_digest(encoder: eqx.Module) -> str:
    """Hash every array path, shape, dtype, and value outside traced forwards.

    The digest also covers the settings of modules that compute values from
    their configuration, such as RoPE periods, and the number of tokens an
    encoder places after its patches (ViT-5's registers), which reorders the
    same arrays' tokens.
    """
    encoder = clear_compute_keys(encoder)
    digest = hashlib.sha256()

    def update(descriptor: list) -> None:
        encoded = json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)

    def is_quant_leaf(node: object) -> bool:
        return is_quantized_weight(node) or is_activation_quantizer(node)

    for path, leaf in jtu.tree_leaves_with_path(encoder, is_leaf=is_quant_leaf):
        if is_quant_leaf(leaf):
            update([jtu.keystr(path), "quantized"])
            digest.update(canonical_quantized_bytes(leaf, include_values=True))
            continue
        if not eqx.is_array(leaf):
            continue
        value = np.asarray(jax.device_get(leaf))
        update([jtu.keystr(path), value.shape, str(value.dtype)])
        digest.update(np.ascontiguousarray(value))
    for path, name, setting in computed_value_settings(encoder):
        update([jtu.keystr(path), name, setting])
    # Only a nonzero count is hashed, so digests recorded for encoders without
    # suffix tokens stay valid.
    num_suffix_tokens = getattr(encoder, "num_suffix_tokens", 0)
    if num_suffix_tokens:
        update(["num_suffix_tokens", num_suffix_tokens])
    for path, node in jtu.tree_leaves_with_path(encoder, is_leaf=is_compute_layer):
        if is_compute_layer(node):
            update([jtu.keystr(path), "compute", canonical_compute_descriptor(node)])
    return digest.hexdigest()
