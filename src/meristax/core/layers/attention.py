import dataclasses
import math
from collections.abc import Callable
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, Int, PRNGKeyArray

from meristax.core._prng import split_for_mode
from meristax.core.layers._apply import _apply_linear, _apply_module_last_dim
from meristax.core.layers._quantize import (
    AttentionActQuant,
    QuantScaleBridges,
    _apply_act_quant,
    _quantize_attention_operands,
)
from meristax.core.layers._registry import make_get, make_register
from meristax.core.layers.activation import get_act
from meristax.core.layers.dropout import DropPathAdd, split_drop_path
from meristax.core.layers.ffn import get_ffn
from meristax.core.layers.norm import LayerScale, get_norm, maybe_layer_scale
from meristax.core.layers.rotary import RotaryFactors, apply_rotary, apply_rotary_qk
from meristax.core.layers.weight_init import (
    WeightInit,
    make_linear,
    weight_init_kwargs,
)

_ATTN_REGISTRY: dict[str, type[eqx.Module]] = {}
_ATTN_BLOCK_REGISTRY: dict[str, type[eqx.Module]] = {}


register_attn = make_register(_ATTN_REGISTRY)


get_attn = make_get(_ATTN_REGISTRY)


register_attn_block = make_register(_ATTN_BLOCK_REGISTRY)


get_attn_block = make_get(_ATTN_BLOCK_REGISTRY)


def _broadcast_attention_mask(
    mask: jax.Array,
    *,
    x_ndim: int,
    shape: tuple[int, ...],
) -> jax.Array:
    """Broadcast a nonzero-is-allowed mask to attention score shape."""

    mask = jnp.asarray(mask) != 0
    if mask.ndim == x_ndim:
        mask = mask[..., None, :, :]
    try:
        return jnp.broadcast_to(mask, shape)
    except ValueError as error:
        raise ValueError(
            f"Attention mask shape {mask.shape} is not broadcastable to "
            f"attention scores with shape {shape}."
        ) from error


AttentionImplementation = Literal["xla", "cudnn"]
_IMPLEMENTATIONS = ("xla", "cudnn")
# cuDNN's fused attention backward requires sequence lengths divisible by 64.
_CUDNN_SEQUENCE_MULTIPLE = 64


def _check_implementation(implementation: str) -> None:
    if implementation not in _IMPLEMENTATIONS:
        raise ValueError(
            f"implementation must be one of {_IMPLEMENTATIONS}, got {implementation!r}."
        )


def _check_cudnn_dropout(
    dropout: eqx.nn.Dropout | None, inference: bool | None
) -> None:
    """Reject attention-probability dropout, which the fused kernel cannot apply."""
    if dropout is None:
        return
    if inference is None:
        inference = dropout.inference
    if not inference and dropout.p != 0:
        raise ValueError(
            "implementation='cudnn' does not support attention dropout. Set the "
            "attention dropout rate to 0, call with inference=True, or use "
            "implementation='xla'."
        )


def _check_cudnn_act_quant(act_quant: AttentionActQuant | None) -> None:
    """Reject cuDNN fused attention when activation quantization is active."""
    if act_quant is not None:
        raise ValueError(
            "implementation='cudnn' does not support active attention activation "
            "quantization (act_quant); switch back to XLA via "
            "`with_attention_implementation(model, 'xla')`."
        )


def _quantizes_attended_values(act_quant: AttentionActQuant | None) -> bool:
    """Whether a quantizer acts on the values or on the probabilities weighting them."""
    return act_quant is not None and (
        act_quant.v is not None or act_quant.probs is not None
    )


def _validate_chunked_probs_quantizer(
    probs_q: Any,
    *,
    total_elements: int | None,
) -> int | None:
    """Validate an attention ``probs`` quantizer for chunked execution and return logical ``n_group``."""
    if probs_q is None or getattr(probs_q, "_is_calibration_probe", False):
        return None
    cls_name = type(probs_q).__name__
    spec = getattr(probs_q, "spec", None)
    if cls_name == "DynamicQuantizer" and spec is not None:
        gran = spec.encoding.scales[0].granularity
        gran_name = type(gran).__name__
        if gran_name == "Tensor":
            raise ValueError(
                "Chunked attention does not support DynamicQuantizer(Tensor()) on probs "
                "because dynamic per-tensor scales depend on all query chunks; use "
                "per-token dynamic quantization or static/learned per-tensor quantization."
            )
        if gran_name == "Channel" and (
            gran.reduce_axes is None or -2 in gran.reduce_axes
        ):
            raise ValueError(
                "Chunked attention does not support DynamicQuantizer reducing over the "
                "query axis on probs; reduce over the key axis (-1) instead."
            )
        if gran_name == "Block" and (gran.axis == -2 or -2 in (gran.reduce_axes or ())):
            raise ValueError(
                "Chunked attention does not support query-axis Block DynamicQuantizer on probs."
            )
        if gran_name == "Block2D" and (
            -2 in gran.axes or -2 in (gran.reduce_axes or ())
        ):
            raise ValueError(
                "Chunked attention does not support query-axis Block2D DynamicQuantizer on probs."
            )
    if cls_name in ("StaticQuantizer", "LearnedQuantizer"):
        scale_arr = (
            getattr(probs_q, "scale", None)
            if cls_name == "StaticQuantizer"
            else getattr(probs_q, "raw_scale", None)
        )
        if (
            scale_arr is not None
            and getattr(scale_arr, "ndim", 0) >= 2
            and scale_arr.shape[-2] != 1
        ):
            raise ValueError(
                f"Chunked attention does not support query-axis-varying {cls_name} "
                f"scales on probs (got scale shape {tuple(scale_arr.shape)})."
            )
    if cls_name == "LearnedQuantizer":
        if total_elements is None:
            raise ValueError(
                "Chunked attention with LearnedQuantizer on probs requires concrete "
                "integer sequence/batch dimensions to compute logical n_group."
            )
        if total_elements == 0:
            return None
        raw_scale = getattr(probs_q, "raw_scale", None)
        raw_size = 1 if raw_scale is None else int(raw_scale.size)
        if raw_size <= 0 or total_elements % raw_size != 0:
            raise ValueError(
                f"Chunked attention probs logical size ({total_elements}) is not "
                f"divisible by LearnedQuantizer.raw_scale.size ({raw_size})."
            )
        return total_elements // raw_size
    return None


def _unfused_dot_product_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    head_dim: int,
    out_dtype: jnp.dtype,
    allowed: jax.Array | None = None,
    bias: jax.Array | None = None,
    attn_drop: Callable[..., jax.Array] | None = None,
    inference: bool | None = None,
    key: PRNGKeyArray | None = None,
    preferred_element_type: jnp.dtype = jnp.float32,
    use_ellipsis: bool = True,
    act_quant: AttentionActQuant | None = None,
    query_valid: jax.Array | None = None,
    key_valid: jax.Array | None = None,
) -> jax.Array:
    """Shared unfused XLA scaled dot-product attention for Attention, CrossAttention, and PrefixAttention."""
    if act_quant is not None:
        q, k, v = _quantize_attention_operands(
            act_quant, q, k, v, query_valid=query_valid, key_valid=key_valid
        )
    qk_sub = "...hqd,...hkd->...hqk" if use_ellipsis else "hqd,hkd->hqk"
    pv_sub = "...hqk,...hkd->...hqd" if use_ellipsis else "hqk,hkd->hqd"
    attn = jnp.einsum(
        qk_sub, q, k, preferred_element_type=preferred_element_type
    ) / jnp.sqrt(head_dim)
    if bias is not None:
        attn = attn + jnp.asarray(bias, preferred_element_type)
    attn = jax.nn.softmax(attn, axis=-1, where=allowed).astype(out_dtype)
    if act_quant is not None and act_quant.probs is not None:
        observed = allowed
        if key_valid is not None:
            keys = jnp.swapaxes(key_valid, -1, -2)
            observed = keys if observed is None else observed & keys
        if query_valid is not None:
            observed = query_valid if observed is None else observed & query_valid
        attn = _apply_act_quant(act_quant.probs, attn, valid_mask=observed)
    if attn_drop is not None:
        attn = attn_drop(attn, inference=inference, key=key)
    return jnp.einsum(pv_sub, attn, v)


def _prepare_chunked_mask(
    allowed: jax.Array,
    *,
    leading: tuple[int, ...],
    q_heads: int,
    kv_heads: int,
    query_len: int,
    key_len: int,
) -> jax.Array:
    mask = jnp.asarray(allowed) != 0
    if mask.ndim == 0:
        raise ValueError("Attention mask must have at least 1 dimension.")
    if mask.shape[-1] not in (1, key_len):
        raise ValueError(
            f"Attention mask key axis {mask.shape[-1]} does not match key_len={key_len}."
        )
    query_indexed = mask.ndim >= 2 and mask.shape[-2] != 1
    if query_indexed and mask.shape[-2] != query_len:
        raise ValueError(
            f"Attention mask query axis {mask.shape[-2]} does not match query_len={query_len}."
        )
    q_axis = query_len if query_indexed else 1
    head_indexed = mask.ndim >= 3 and mask.shape[-3] != 1
    if head_indexed and mask.shape[-3] != q_heads:
        raise ValueError(
            f"Attention mask head axis {mask.shape[-3]} must be 1 or q_heads={q_heads}."
        )
    h_axis = q_heads if head_indexed else 1
    target_shape = (*leading, h_axis, q_axis, key_len)
    try:
        mask = jnp.broadcast_to(mask, target_shape)
    except ValueError as error:
        raise ValueError(
            f"Attention mask shape {allowed.shape} is not broadcastable to {target_shape}."
        ) from error
    batch = math.prod(leading)
    if head_indexed:
        return mask.reshape(batch, kv_heads, q_heads // kv_heads, q_axis, key_len)
    return mask.reshape(batch, 1, 1, q_axis, key_len)


def chunked_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    allowed: jax.Array | None = None,
    *,
    chunk_size: int,
    scale: float | None = None,
    inference: bool | None = True,
    act_quant: AttentionActQuant | None = None,
    query_valid: jax.Array | None = None,
    key_valid: jax.Array | None = None,
) -> jax.Array:
    """Memory-bounded XLA dot-product attention over ``(*leading, heads, seq, head_dim)``.

    Supports native GQA/MQA (``q_heads % kv_heads == 0``) without repeating KV
    tensors, accumulates logits and softmax in float32, casts attention weights
    to ``v.dtype`` before ``weights @ v``, skips padding and ``jax.lax.map``
    when ``query_len <= chunk_size``, skips query padding when divisible, and
    rematerializes per-chunk backward activations strictly when
    ``inference is False``.
    """
    if inference is not None and not isinstance(inference, bool):
        raise TypeError(
            f"inference must be a Python bool or None, got {type(inference).__name__}."
        )
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
    if q.ndim < 3 or k.ndim != q.ndim or v.ndim != q.ndim:
        raise ValueError(
            f"q, k, v must have matching rank >= 3, got {q.shape}, {k.shape}, {v.shape}."
        )

    *leading, q_heads, query_len, head_dim = q.shape
    *k_leading, kv_heads, key_len, k_head_dim = k.shape
    *v_leading, v_heads, v_key_len, value_dim = v.shape
    if (
        tuple(leading) != tuple(k_leading)
        or tuple(leading) != tuple(v_leading)
        or k_head_dim != head_dim
        or v_heads != kv_heads
        or v_key_len != key_len
    ):
        raise ValueError(
            f"Incompatible attention shapes q={q.shape}, k={k.shape}, v={v.shape}."
        )
    if q_heads % kv_heads != 0:
        raise ValueError(
            f"q_heads ({q_heads}) must be divisible by kv_heads ({kv_heads})."
        )

    groups = q_heads // kv_heads
    batch = math.prod(leading)
    probs_n_group: int | None = None
    if act_quant is not None:
        concrete_dims = all(
            type(d) is int for d in (*leading, q_heads, query_len, key_len)
        )
        total_elements = (
            batch * q_heads * query_len * key_len if concrete_dims else None
        )
        probs_n_group = _validate_chunked_probs_quantizer(
            act_quant.probs, total_elements=total_elements
        )
        q, k, v = _quantize_attention_operands(
            act_quant, q, k, v, query_valid=query_valid, key_valid=key_valid
        )

    q_5d = q.reshape(batch, kv_heads, groups, query_len, head_dim)
    k_4d = k.reshape(batch, kv_heads, key_len, head_dim)
    v_4d = v.reshape(batch, kv_heads, key_len, value_dim)
    mask_5d = (
        None
        if allowed is None
        else _prepare_chunked_mask(
            allowed,
            leading=tuple(leading),
            q_heads=q_heads,
            kv_heads=kv_heads,
            query_len=query_len,
            key_len=key_len,
        )
    )
    resolved_scale = head_dim**-0.5 if scale is None else float(scale)

    def attend(
        q_chunk: jax.Array,
        mask_chunk: jax.Array | None,
        tail_mask: jax.Array | None = None,
    ) -> jax.Array:
        logits = jnp.einsum(
            "bhgqd,bhkd->bhgqk", q_chunk, k_4d, preferred_element_type=jnp.float32
        )
        if resolved_scale != 1.0:
            logits = logits * jnp.asarray(resolved_scale, dtype=jnp.float32)
        weights = jax.nn.softmax(logits, axis=-1, where=mask_chunk).astype(v_4d.dtype)
        if act_quant is not None and act_quant.probs is not None:
            q_chunk_len = weights.shape[3]
            weights_4d = weights.reshape(batch, q_heads, q_chunk_len, key_len)
            valid_mask_4d: jax.Array | None = None
            if mask_chunk is not None:
                valid_mask_4d = mask_chunk.reshape(
                    batch,
                    mask_chunk.shape[1] * mask_chunk.shape[2],
                    mask_chunk.shape[3],
                    key_len,
                )
            if key_valid is not None:
                valid_keys = jnp.broadcast_to(
                    key_valid, (*leading, 1, key_len, 1)
                ).reshape(batch, 1, 1, key_len)
                valid_mask_4d = (
                    valid_keys if valid_mask_4d is None else valid_mask_4d & valid_keys
                )
            if tail_mask is not None:
                valid_mask_4d = (
                    tail_mask if valid_mask_4d is None else (valid_mask_4d & tail_mask)
                )
            weights_4d = _apply_act_quant(
                act_quant.probs,
                weights_4d,
                n_group=probs_n_group,
                valid_mask=valid_mask_4d,
            )
            weights = weights_4d.reshape(batch, kv_heads, groups, q_chunk_len, key_len)
        return jnp.einsum("bhgqk,bhkd->bhgqd", weights, v_4d)

    # Slice query validity together with the tail. It only filters observers,
    # never softmax itself, and avoids a quadratic query-by-key mask.
    query_rows = None
    if (
        query_valid is not None
        and act_quant is not None
        and act_quant.probs is not None
    ):
        query_rows = jnp.broadcast_to(query_valid, (*leading, 1, query_len, 1)).reshape(
            batch, 1, query_len, 1
        )
    if query_len <= chunk_size:
        out = attend(q_5d, mask_5d, query_rows)
        return out.reshape(*leading, q_heads, query_len, value_dim)

    pad_q = (-query_len) % chunk_size
    padded_q = query_len + pad_q
    num_chunks = padded_q // chunk_size
    if pad_q > 0:
        q_5d = jnp.pad(q_5d, ((0, 0), (0, 0), (0, 0), (0, pad_q), (0, 0)))
    q_chunks = jnp.moveaxis(
        q_5d.reshape(batch, kv_heads, groups, num_chunks, chunk_size, head_dim), 3, 0
    )

    need_tail_mask = (
        act_quant is not None
        and act_quant.probs is not None
        and (pad_q > 0 or query_rows is not None)
    )

    def valid_queries(cid: jax.Array) -> jax.Array:
        q_idx = cid * chunk_size + jnp.arange(chunk_size, dtype=jnp.int32)
        tail = (q_idx < query_len)[None, None, :, None]
        if query_rows is not None:
            tail = tail & query_rows[:, :, jnp.minimum(q_idx, query_len - 1), :]
        return tail

    if mask_5d is not None and mask_5d.shape[3] == query_len:
        if pad_q > 0:
            mask_5d = jnp.pad(
                mask_5d,
                ((0, 0), (0, 0), (0, 0), (0, pad_q), (0, 0)),
                constant_values=False,
            )
        mask_chunks = jnp.moveaxis(
            mask_5d.reshape(
                batch,
                mask_5d.shape[1],
                mask_5d.shape[2],
                num_chunks,
                chunk_size,
                key_len,
            ),
            3,
            0,
        )

        if need_tail_mask:
            chunk_ids = jnp.arange(num_chunks, dtype=jnp.int32)

            def chunk_body_tail(
                triple: tuple[jax.Array, jax.Array, jax.Array],
            ) -> jax.Array:
                q_c, m_c, cid = triple
                t_mask = valid_queries(cid)
                return attend(q_c, m_c, t_mask)

            body = (
                jax.checkpoint(chunk_body_tail)
                if inference is False
                else chunk_body_tail
            )
            out_chunks = jax.lax.map(body, (q_chunks, mask_chunks, chunk_ids))
        else:

            def chunk_body(pair: tuple[jax.Array, jax.Array]) -> jax.Array:
                return attend(pair[0], pair[1])

            body = jax.checkpoint(chunk_body) if inference is False else chunk_body
            out_chunks = jax.lax.map(body, (q_chunks, mask_chunks))
    elif need_tail_mask:
        chunk_ids = jnp.arange(num_chunks, dtype=jnp.int32)

        def chunk_body_static_mask_tail(
            pair: tuple[jax.Array, jax.Array],
        ) -> jax.Array:
            q_c, cid = pair
            t_mask = valid_queries(cid)
            return attend(q_c, mask_5d, t_mask)

        body = (
            jax.checkpoint(chunk_body_static_mask_tail)
            if inference is False
            else chunk_body_static_mask_tail
        )
        out_chunks = jax.lax.map(body, (q_chunks, chunk_ids))
    else:

        def chunk_body_static_mask(q_chunk: jax.Array) -> jax.Array:
            return attend(q_chunk, mask_5d)

        body = (
            jax.checkpoint(chunk_body_static_mask)
            if inference is False
            else chunk_body_static_mask
        )
        out_chunks = jax.lax.map(body, q_chunks)

    out = jnp.moveaxis(out_chunks, 0, 3).reshape(
        batch, kv_heads, groups, padded_q, value_dim
    )
    if pad_q > 0:
        out = out[:, :, :, :query_len, :]
    return out.reshape(*leading, q_heads, query_len, value_dim)


def _fused_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    allowed: jax.Array | None = None,
    *,
    bias: jax.Array | None = None,
    scale: float | None = None,
    key_value_seq_lengths: jax.Array | None = None,
    implementation: AttentionImplementation = "cudnn",
) -> jax.Array:
    """Fused dot-product attention over ``(..., heads, seq, head_dim)`` inputs.

    ``allowed`` broadcasts to ``(..., heads, query, key)``. Fully masked query rows
    return zeros, as in the unfused path. Keys and values may have fewer heads
    than queries if that number divides the query heads. ``implementation`` is
    passed to :func:`jax.nn.dot_product_attention`; ``"xla"`` lets CPU tests
    check the padding and masking.

    ``key_value_seq_lengths`` replaces ``allowed`` when the valid keys are packed
    at the front: it broadcasts to the leading shape ``q.shape[:-3]`` (a scalar
    for unbatched inputs) and gives the number of valid keys of each entry, so a
    variable key count needs no dense mask. Entries whose length is 0 return
    zeros.

    ``bias`` is added to the scaled logits and broadcasts to
    ``(..., heads, query, key)``. The kernels add it in the dtype of ``q``, so
    under cuDNN it is rounded to bfloat16 or float16 first.
    """
    if allowed is not None and key_value_seq_lengths is not None:
        raise ValueError("Pass either allowed or key_value_seq_lengths, not both.")
    if implementation == "cudnn" and q.dtype not in (jnp.bfloat16, jnp.float16):
        raise ValueError(
            "implementation='cudnn' requires bfloat16 or float16 attention inputs, "
            f"got {q.dtype}. Cast the model or use implementation='xla'."
        )
    *leading, heads, query_len, head_dim = q.shape
    if implementation == "cudnn" and (head_dim > 128 or head_dim % 8 != 0):
        raise ValueError(
            "implementation='cudnn' requires head_dim <= 128 and divisible by 8, "
            f"got head_dim={head_dim}. Use implementation='xla'."
        )
    key_len = k.shape[-2]
    padded_query = query_len + -query_len % _CUDNN_SEQUENCE_MULTIPLE
    padded_key = key_len + -key_len % _CUDNN_SEQUENCE_MULTIPLE

    def batch_first(x: jax.Array, length: int) -> jax.Array:
        x = jnp.swapaxes(x, -3, -2)
        x = x.reshape(-1, *x.shape[-3:])
        return jnp.pad(x, ((0, 0), (0, length - x.shape[1]), (0, 0), (0, 0)))

    def batch_scores(x: jax.Array) -> jax.Array:
        # Materialize every head: a broadcast head axis fails under vmap
        # (jax-ml/jax#34920). Padded queries and keys get zeros (False).
        x = jnp.broadcast_to(x, (*leading, heads, query_len, key_len))
        return jnp.pad(
            x.reshape(-1, heads, query_len, key_len),
            ((0, 0), (0, 0), (0, padded_query - query_len), (0, padded_key - key_len)),
        )

    q = batch_first(q, padded_query)
    k, v = batch_first(k, padded_key), batch_first(v, padded_key)
    batch = q.shape[0]
    if bias is not None:
        bias = batch_scores(jnp.asarray(bias, q.dtype))
    if allowed is None:
        if key_value_seq_lengths is None:
            lengths = jnp.full((batch,), key_len, jnp.int32)
        else:
            lengths = jnp.asarray(key_value_seq_lengths, jnp.int32)
            lengths = jnp.broadcast_to(lengths, tuple(leading)).reshape(batch)
        out = jax.nn.dot_product_attention(
            q,
            k,
            v,
            bias=bias,
            scale=scale,
            query_seq_lengths=jnp.full((batch,), query_len, jnp.int32),
            key_value_seq_lengths=lengths,
            implementation=implementation,
        )
        if key_value_seq_lengths is not None:
            # Without a valid key the kernels return an average of the values.
            out = jnp.where((lengths > 0)[:, None, None, None], out, 0)
    else:
        mask = batch_scores(allowed)
        out = jax.nn.dot_product_attention(
            q, k, v, bias=bias, mask=mask, scale=scale, implementation=implementation
        )
        # cuDNN returns the mean value for fully masked rows instead of zeros.
        has_key = jnp.swapaxes(jnp.any(mask, axis=-1), 1, 2)
        out = jnp.where(has_key[..., None], out, 0)
    out = out[:, :query_len].reshape(*leading, query_len, heads, head_dim)
    return jnp.swapaxes(out, -3, -2)


def with_attention_implementation[Model](
    model: Model, implementation: AttentionImplementation
) -> Model:
    """Return ``model`` with every attention module using ``implementation``.

    ``"cudnn"`` runs core and tabular attention through NVIDIA cuDNN's fused
    kernel (:func:`jax.nn.dot_product_attention`), which computes logits in
    float32 without materializing them. It requires a CUDA GPU, bfloat16 or
    float16 inputs, and inactive attention dropout, and it cannot be exported
    with jax2onnx; switch back to ``"xla"`` before exporting. Parameters and
    checkpoint layouts are unchanged. The setting is static, so compiled
    functions retrace after switching.
    """
    _check_implementation(implementation)

    def is_attention(node) -> bool:
        return isinstance(node, eqx.Module) and any(
            field.name == "implementation" for field in dataclasses.fields(node)
        )

    def switch(node):
        if not is_attention(node):
            return node
        if implementation == "cudnn":
            _check_cudnn_act_quant(getattr(node, "act_quant", None))
        # tree_at cannot replace static fields, and copy.copy returns the same
        # module, so rebuild the instance as Equinox's unflattening does.
        switched = object.__new__(type(node))
        switched.__dict__.update(node.__dict__)
        object.__setattr__(switched, "implementation", implementation)
        return switched

    return jax.tree.map(switch, model, is_leaf=is_attention)


@register_attn()
class Attention(eqx.Module):
    """Multi-head self attention over tensors shaped ``(..., seq, dim)``.

    Masks use nonzero/``True`` entries for allowed query-key pairs. They may be
    batch-aligned with shape ``(..., query, key)`` or directly broadcastable to
    ``(..., heads, query, key)``. Fully masked query rows receive zero attention
    probability mass.

    ``implementation="cudnn"`` selects the fused kernel described in
    :func:`with_attention_implementation`.

    ``weight_init`` redraws ``qkv`` and ``proj`` at construction under one of
    the schemes of :mod:`meristax.core.layers.weight_init`, with ``qkv`` drawn
    as three projections.
    """

    dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    implementation: AttentionImplementation = eqx.field(static=True)

    qkv: eqx.nn.Linear
    proj: eqx.nn.Linear
    q_norm: eqx.Module
    k_norm: eqx.Module
    attn_drop: eqx.nn.Dropout
    proj_drop: eqx.nn.Dropout
    act_quant: AttentionActQuant | None

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        key: PRNGKeyArray,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: str | type[eqx.Module] = "layernorm",
        eps: float = 1e-5,
        implementation: AttentionImplementation = "xla",
        weight_init: WeightInit = "default",
        **kwargs,
    ):
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dim = dim
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"
        _check_implementation(implementation)
        self.implementation = implementation

        key_qkv, key_proj = jr.split(key, 2)
        norm_layer = get_norm(norm_layer)
        self.qkv = make_linear(
            dim, dim * 3, weight_init, "qkv", use_bias=qkv_bias, key=key_qkv, chunks=3
        )
        self.proj = make_linear(
            dim, dim, weight_init, "proj", use_bias=proj_bias, key=key_proj
        )
        self.q_norm = (
            norm_layer(self.head_dim, eps=eps) if qk_norm else eqx.nn.Identity()
        )
        self.k_norm = (
            norm_layer(self.head_dim, eps=eps) if qk_norm else eqx.nn.Identity()
        )
        self.attn_drop = eqx.nn.Dropout(attn_drop)
        self.proj_drop = eqx.nn.Dropout(proj_drop)
        self.act_quant = None

    def _quant_scale_bridges(self) -> QuantScaleBridges:
        if _quantizes_attended_values(self.act_quant):
            return ()
        return (("qkv", ("proj",), (2 * self.dim, 3 * self.dim)),)

    def __call__(
        self,
        x: Float[Array, "... seqlen dim"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        mask: Array | None = None,
        rotary: RotaryFactors | None = None,
        *,
        valid_mask: jax.Array | None = None,
    ) -> Float[Array, "... seqlen dim"]:
        key1, key2 = split_for_mode(key, 2, inference=inference)

        valid = None if valid_mask is None else jnp.expand_dims(valid_mask, -3)
        qkv = self._project_qkv(
            x, key=key, inference=inference, valid_mask=valid_mask
        ).reshape(*x.shape[:-1], 3, self.num_heads, self.head_dim)
        q, k, v = jnp.moveaxis(qkv, -3, 0)
        q, k, v = (jnp.swapaxes(value, -3, -2) for value in (q, k, v))
        q = _apply_module_last_dim(self.q_norm, q)
        k = _apply_module_last_dim(self.k_norm, k)

        if rotary is not None:
            if rotary.feature_dim != self.head_dim:
                raise ValueError(
                    f"Rotary factor dimension ({rotary.feature_dim}) must equal "
                    f"head_dim ({self.head_dim})."
                )
            q, k = apply_rotary_qk(q, k, rotary)

        allowed = None
        if mask is not None:
            allowed = _broadcast_attention_mask(
                mask,
                x_ndim=x.ndim,
                shape=(*q.shape[:-1], k.shape[-2]),
            )
        if self.implementation == "cudnn":
            _check_cudnn_act_quant(self.act_quant)
            _check_cudnn_dropout(self.attn_drop, inference)
            x = _fused_attention(q, k, v, allowed)
        else:
            x = _unfused_dot_product_attention(
                q,
                k,
                v,
                head_dim=self.head_dim,
                out_dtype=x.dtype,
                allowed=allowed,
                attn_drop=self.attn_drop,
                inference=inference,
                key=key1,
                preferred_element_type=jnp.float32,
                use_ellipsis=True,
                act_quant=self.act_quant,
                query_valid=valid,
                key_valid=valid,
            )

        x = jnp.swapaxes(x, -3, -2).reshape(*x.shape[:-3], x.shape[-2], self.dim)
        x = _apply_module_last_dim(
            self.proj, x, key=key, inference=inference, site=1, valid_mask=valid_mask
        )
        return self.proj_drop(x, inference=inference, key=key2)

    def _project_qkv(
        self,
        x: jax.Array,
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        valid_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Project tokens to queries, keys, and values.

        *key* is the attention's own key; ``proj`` uses site 1.
        """
        return _apply_module_last_dim(
            self.qkv, x, key=key, inference=inference, valid_mask=valid_mask
        )


class CrossAttention(eqx.Module):
    """Multi-head attention from query tokens to separate context tokens.

    Queries come from ``x`` with shape ``(query, dim)``, keys from ``context``
    with shape ``(key, kv_dim)``, and values from ``values``, which defaults to
    ``context``. DETR-style attention needs them apart, because it adds position
    encodings to queries and keys only. All three are projected to
    ``internal_dim`` (``dim`` by default; SAM's two-way transformer halves it),
    and the attended values are projected back to ``dim``.

    ``rotary`` rotates the projected queries and ``key_rotary`` the projected
    keys, independently; values are never rotated. Unlike
    :class:`Attention`, each takes its own factors, since queries and keys can
    have different lengths.

    ``key_mask`` uses ``True`` for keys to attend to and broadcasts to
    ``(heads, query, key)``, so a ``(key,)`` mask applies to every query. Fully
    masked query rows attend to nothing, so their output is ``proj``'s bias.
    ``bias`` is added to the scaled logits and broadcasts to the same shape;
    the XLA path adds it in float32, the cuDNN kernel in the input dtype. The
    layer has no dropout; ``key`` and ``inference`` reach only projections
    replaced by layers that need them (see :mod:`meristax.core.layers._apply`).

    ``implementation="cudnn"`` selects the fused kernel described in
    :func:`with_attention_implementation`.
    """

    dim: int = eqx.field(static=True)
    kv_dim: int = eqx.field(static=True)
    internal_dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    implementation: AttentionImplementation = eqx.field(static=True)

    q: eqx.nn.Linear
    k: eqx.nn.Linear
    v: eqx.nn.Linear
    proj: eqx.nn.Linear
    act_quant: AttentionActQuant | None

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        key: PRNGKeyArray,
        kv_dim: int | None = None,
        internal_dim: int | None = None,
        implementation: AttentionImplementation = "xla",
    ):
        kv_dim = dim if kv_dim is None else kv_dim
        internal_dim = dim if internal_dim is None else internal_dim
        if internal_dim % num_heads != 0:
            raise ValueError(
                f"internal_dim ({internal_dim}) must be divisible by num_heads "
                f"({num_heads})."
            )
        _check_implementation(implementation)
        self.dim = dim
        self.kv_dim = kv_dim
        self.internal_dim = internal_dim
        self.num_heads = num_heads
        self.implementation = implementation

        key_q, key_k, key_v, key_proj = jr.split(key, 4)
        self.q = eqx.nn.Linear(dim, internal_dim, key=key_q)
        self.k = eqx.nn.Linear(kv_dim, internal_dim, key=key_k)
        self.v = eqx.nn.Linear(kv_dim, internal_dim, key=key_v)
        self.proj = eqx.nn.Linear(internal_dim, dim, key=key_proj)
        self.act_quant = None

    @property
    def head_dim(self) -> int:
        return self.internal_dim // self.num_heads

    def _quant_scale_bridges(self) -> QuantScaleBridges:
        if _quantizes_attended_values(self.act_quant):
            return ()
        return (("v", ("proj",), None),)

    def __call__(
        self,
        x: Float[Array, "query dim"],
        context: Float[Array, "key kv_dim"],
        *,
        values: Float[Array, "key kv_dim"] | None = None,
        rotary: RotaryFactors | None = None,
        key_rotary: RotaryFactors | None = None,
        key_mask: Array | None = None,
        bias: Array | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool = True,
    ) -> Float[Array, "query dim"]:
        mode = {"key": key, "inference": inference}
        q = self._split_heads(_apply_linear(self.q, x, site=0, **mode), rotary)
        k = self._split_heads(
            _apply_linear(self.k, context, site=1, **mode), key_rotary
        )
        v = self._split_heads(
            _apply_linear(self.v, context if values is None else values, site=2, **mode)
        )

        allowed = None
        if key_mask is not None:
            allowed = jnp.broadcast_to(
                jnp.asarray(key_mask, dtype=bool),
                (self.num_heads, x.shape[0], context.shape[0]),
            )
        if self.implementation == "cudnn":
            _check_cudnn_act_quant(self.act_quant)
            out = _fused_attention(q, k, v, allowed, bias=bias)
        else:
            out = _unfused_dot_product_attention(
                q,
                k,
                v,
                head_dim=self.head_dim,
                out_dtype=x.dtype,
                allowed=allowed,
                bias=bias,
                preferred_element_type=jnp.float32,
                use_ellipsis=False,
                act_quant=self.act_quant,
            )

        return self._project_output(out, **mode)

    def attend_packed(
        self,
        queries: Float[Array, "query internal_dim"],
        keys: Float[Array, "key internal_dim"],
        values: Float[Array, "key kv_dim"],
        key_length: Int[Array, ""],
        *,
        chunk_size: int,
        rotary: RotaryFactors | None = None,
        key_rotary: RotaryFactors | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool = True,
    ) -> Float[Array, "query dim"]:
        """Attend to the first ``key_length`` pairs using preprojected queries and keys.

        Supply values before projection. XLA chunks queries to bound the logits
        allocation. cuDNN takes the valid key count directly. The projection
        sites and rotary convention match :meth:`__call__`.
        """
        mode = {"key": key, "inference": inference}
        q = self._split_heads(queries, rotary)
        k = self._split_heads(keys, key_rotary)
        v = self._split_heads(_apply_linear(self.v, values, site=2, **mode))
        if self.implementation == "cudnn":
            _check_cudnn_act_quant(self.act_quant)
            out = _fused_attention(q, k, v, key_value_seq_lengths=key_length)
        else:
            out = chunked_attention(
                q,
                k,
                v,
                allowed=(jnp.arange(keys.shape[0]) < key_length)[None, None, :],
                chunk_size=chunk_size,
                inference=inference,
                act_quant=self.act_quant,
            )
        return self._project_output(out, **mode)

    def _split_heads(
        self, projected: jax.Array, rotary: RotaryFactors | None = None
    ) -> jax.Array:
        heads = projected.reshape(projected.shape[0], self.num_heads, self.head_dim)
        heads = jnp.swapaxes(heads, 0, 1)
        return heads if rotary is None else apply_rotary(heads, rotary)

    def _project_output(
        self, out: jax.Array, *, key: PRNGKeyArray | None, inference: bool
    ) -> jax.Array:
        out = jnp.swapaxes(out, 0, 1).reshape(out.shape[1], self.internal_dim)
        return _apply_linear(self.proj, out, key=key, inference=inference, site=3)


@register_attn_block()
class AttentionBlock(eqx.Module):
    """Pre-norm transformer block for sequence tensors.

    ``mask`` applies to both attention and the feed-forward layer by default.
    ``attn_mask`` and ``ffn_mask`` override it when those layers need masks with
    different axis layouts.

    ``weight_init`` is passed to the attention and feed-forward layers that take
    it; a layer without that parameter keeps its own initialization. A
    ``weight_init`` entry in ``ffn_kwargs`` overrides it for the feed-forward
    layer.
    """

    prenorm: eqx.Module
    postnorm: eqx.Module
    norm: eqx.Module
    ls1: LayerScale | eqx.nn.Identity
    ls2: LayerScale | eqx.nn.Identity
    attn: eqx.Module
    mlp: eqx.Module
    drop_path1: DropPathAdd
    drop_path2: DropPathAdd

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        key: PRNGKeyArray,
        mlp_ratio: float = 4.0,
        drop_path: float | list[float] = 0.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        act_layer: str | Callable = "gelu",
        attn_layer: str | type[eqx.Module] = "attention",
        ffn_layer: str | type[eqx.Module] = "mlp",
        ffn_bias: bool = True,
        ffn_norm: bool = False,
        ffn_kwargs: dict | None = None,
        norm_layer: str | type[eqx.Module] = "layernorm",
        post_attention_norm: bool = False,
        init_values: float | None = None,
        eps: float = 1e-5,
        weight_init: WeightInit = "default",
        **kwargs,
    ):
        ffn_kwargs = {} if ffn_kwargs is None else ffn_kwargs
        key_attn, key_mlp = jr.split(key, 2)
        act_layer = get_act(act_layer)
        attn_layer = get_attn(attn_layer)
        ffn_layer = get_ffn(ffn_layer)
        norm_layer = get_norm(norm_layer)

        dr1, dr2 = split_drop_path(drop_path)

        self.prenorm = norm_layer(dim, eps=eps)
        self.postnorm = (
            norm_layer(dim, eps=eps) if post_attention_norm else eqx.nn.Identity()
        )
        self.norm = norm_layer(dim, eps=eps)
        self.attn = attn_layer(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
            eps=eps,
            key=key_attn,
            **weight_init_kwargs(attn_layer, weight_init),
        )
        self.mlp = ffn_layer(
            in_dim=dim,
            hidden_dim=int(dim * mlp_ratio),
            act_layer=act_layer,
            norm_layer=norm_layer if ffn_norm else None,
            dropout_rate=proj_drop,
            bias=ffn_bias,
            eps=eps,
            key=key_mlp,
            **(weight_init_kwargs(ffn_layer, weight_init) | ffn_kwargs),
        )
        self.drop_path1 = DropPathAdd(dr1)
        self.drop_path2 = DropPathAdd(dr2)
        self.ls1 = maybe_layer_scale(dim, axis=1, init_values=init_values)
        self.ls2 = maybe_layer_scale(dim, axis=1, init_values=init_values)

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        *,
        mask: Float[Array, ""] | None = None,
        attn_mask: Float[Array, ""] | None = None,
        ffn_mask: Float[Array, ""] | None = None,
        valid_mask: jax.Array | None = None,
        **kwargs,
    ) -> Float[Array, "seqlen dim"]:
        key_attn, key_mlp, key_dr1, key_dr2 = split_for_mode(
            key, 4, inference=inference
        )
        attn_mask = mask if attn_mask is None else attn_mask
        ffn_mask = mask if ffn_mask is None else ffn_mask
        attn_kwargs = {"mask": attn_mask} if attn_mask is not None else {}
        ffn_kwargs = {"mask": ffn_mask} if ffn_mask is not None else {}
        if valid_mask is not None:
            attn_kwargs["valid_mask"] = valid_mask
            ffn_kwargs["valid_mask"] = valid_mask
        attn_kwargs = (
            attn_kwargs | {"rotary": kwargs["rotary"]}
            if kwargs.get("rotary") is not None
            else attn_kwargs
        )
        x = self.drop_path1(
            x,
            self.ls1(
                jax.vmap(self.postnorm)(
                    self.attn(
                        jax.vmap(self.prenorm)(x),
                        inference=inference,
                        key=key_attn,
                        **attn_kwargs,
                    )
                )
            ),
            inference=inference,
            key=key_dr1,
        )
        x = self.drop_path2(
            x,
            self.ls2(
                self.mlp(
                    jax.vmap(self.norm)(x),
                    inference=inference,
                    key=key_mlp,
                    **ffn_kwargs,
                )
            ),
            inference=inference,
            key=key_dr2,
        )
        return x
