"""Content identity for frozen vision-encoder parameters."""

from __future__ import annotations

import hashlib
import json

import equinox as eqx
import jax.tree_util as jtu

from meristax._safetensors import iter_host_bytes
from meristax.core._quantize import (
    canonical_compute_descriptor,
    clear_compute_keys,
    is_compute_layer,
    is_quantized_leaf,
    iter_quantized_bytes,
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

    for path, leaf in jtu.tree_leaves_with_path(encoder, is_leaf=is_quantized_leaf):
        if is_quantized_leaf(leaf):
            update([jtu.keystr(path), "quantized"])
            for chunk in iter_quantized_bytes(leaf, include_values=True):
                digest.update(chunk)
            continue
        if not eqx.is_array(leaf):
            continue
        update([jtu.keystr(path), leaf.shape, str(leaf.dtype)])
        for chunk in iter_host_bytes(leaf):
            digest.update(chunk)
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
