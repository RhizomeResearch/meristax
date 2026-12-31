"""Internal leaf-level float storage and half-shifted ULP bf16+int8 split primitives."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.core
import jax.numpy as jnp
from jax.sharding import NamedSharding


def _with_sharding(value: jax.Array, reference: Any | None) -> jax.Array:
    if reference is None:
        return value
    sharding = getattr(reference, "sharding", None)
    if sharding is None or not hasattr(value, "shape"):
        return value
    if getattr(value, "sharding", None) == sharding:
        return value
    return jax.lax.with_sharding_constraint(value, sharding)


def _needs_bf16_stochastic_key(
    target_dtype: Any,
    *,
    stochastic: bool = True,
) -> bool:
    """Return True when storing into ``target_dtype`` requires a BF16 rounding key."""
    return bool(stochastic and jnp.dtype(target_dtype) == jnp.dtype(jnp.bfloat16))


_THREEFRY2X32_ROUNDS = 12
_THREEFRY2X32_ROTS: tuple[int, ...] = (13, 15, 26, 6, 17, 29, 16, 24)
_THREEFRY2X32_PARITY = 0x1BD11BDA
_THREEFRY2X32_WEYL0 = 0x9E3779B9
_THREEFRY2X32_WEYL1 = 0xBB67AE85


def _key_to_words(key: jax.Array) -> jax.Array:
    """Extract ``uint32`` ``(..., 2)`` words from a single or batched PRNG key.

    Avoids per-leaf scalar 20-round ``jax.random.bits`` kernels for Threefry
    and RBG keys while remaining bit-identical between batched ``split``
    outputs and individual indexed child keys. Already-unwrapped ``uint32``
    word pairs pass through unchanged.
    """
    is_typed = jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key)
    raw = jax.random.key_data(key) if is_typed else jnp.asarray(key, dtype=jnp.uint32)
    if raw.ndim >= 1 and raw.shape[-1] == 2:
        return raw
    if raw.ndim >= 1 and raw.shape[-1] == 4:
        # RBG duplicates the two seed words. XOR alone cancels every such key.
        left, right = raw[..., :2], raw[..., 2:]
        repeated = jnp.all(left == right, axis=-1, keepdims=True)
        return jnp.where(repeated, left, left ^ right)
    if is_typed:
        if key.ndim == 0:
            return jax.random.bits(key, (2,), dtype=jnp.uint32)
        flat = jax.vmap(lambda k: jax.random.bits(k, (2,), dtype=jnp.uint32))(
            key.reshape((-1,))
        )
        return flat.reshape((*key.shape, 2))
    raise ValueError(f"Unsupported PRNG key shape {key.shape!r} / dtype {key.dtype!r}.")


def _rotl32(x: jax.Array, bits: int) -> jax.Array:
    return jax.lax.bitwise_or(
        jax.lax.shift_left(x, jnp.uint32(bits)),
        jax.lax.shift_right_logical(x, jnp.uint32(32 - bits)),
    )


def _explicit_iota_sharding(like: Any, shape: tuple[int, ...]) -> Any:
    """Return ``like``'s explicit sharding when active and shape-matched."""
    if like is None or not jax.sharding.get_abstract_mesh().explicit_axes:
        return None
    if tuple(getattr(like, "shape", ())) != shape:
        return None
    sharding = (
        jax.typeof(like).sharding
        if isinstance(like, (jax.Array, jax.core.Tracer))
        else getattr(like, "sharding", None)
    )
    if (
        isinstance(sharding, NamedSharding)
        and getattr(sharding, "spec", None) is not None
        and len(sharding.spec) <= len(shape)
    ):
        return sharding
    return None


def _threefry_u32_from_words_impl(
    key_words: jax.Array,
    shape: tuple[int, ...],
    out_sharding: Any = None,
) -> jax.Array:
    """Elementwise 12-round Weyl-premixed Threefry-2x32-12 ``uint32`` generator.

    JAX's ``jax.random.bits`` / ``uniform`` / ``bernoulli`` split counters in
    half via ``iota_2x32_shape`` and ``concatenate``. Across many equal-shaped
    leaves, XLA GPU CSEs that counter array and horizontally fuses the rounding
    epilogues across leaves, pinning O(L) FP32 temporaries live in HBM.
    Computing per-element Threefry-2x32-12 (the BigCrush-passing 12-round
    variant) directly from leaf-keyed ``broadcasted_iota`` inside a
    shape-cached JIT kernel keeps every stochastic rounding step above XLA
    GPU's horizontal-fusion instruction threshold (avoiding the >10x multi-leaf
    mega-fusion seen at <12 rounds on 4-9 MiB tensors) so each leaf stays
    vertically fused at O(max_leaf) transient HBM while remaining bit-exact
    across 1-device and multi-device Auto/Explicit meshes (and natively sharded
    at source under ``AxisType.Explicit`` via ``out_sharding``).
    """
    if 0 in shape:
        return jnp.zeros(shape, dtype=jnp.uint32, out_sharding=out_sharding)

    k0 = jax.lax.bitwise_xor(key_words[0], jnp.uint32(_THREEFRY2X32_WEYL0))
    k1 = jax.lax.bitwise_xor(key_words[1], jnp.uint32(_THREEFRY2X32_WEYL1))

    if len(shape) == 0:
        x0, x1 = k0, k1
    else:
        # Partition axes into two balanced uint32 lanes; adding k0/k1 on the first
        # axis prevents XLA CSE of coordinate arithmetic across equal-shaped leaves.
        left_axes: list[int] = []
        right_axes: list[int] = []
        left_prod = 1
        right_prod = 1
        for ax_i, dim in enumerate(shape):
            if left_prod <= right_prod:
                left_axes.append(ax_i)
                left_prod *= dim
            else:
                right_axes.append(ax_i)
                right_prod *= dim

        x0 = jax.lax.add(
            jax.lax.broadcasted_iota(
                jnp.uint32, shape, left_axes[0], out_sharding=out_sharding
            ),
            k0,
        )
        for ax_i in left_axes[1:]:
            x0 = jax.lax.add(
                jax.lax.mul(x0, jnp.uint32(shape[ax_i] & 0xFFFFFFFF)),
                jax.lax.broadcasted_iota(
                    jnp.uint32, shape, ax_i, out_sharding=out_sharding
                ),
            )
        if right_axes:
            x1 = jax.lax.add(
                jax.lax.broadcasted_iota(
                    jnp.uint32, shape, right_axes[0], out_sharding=out_sharding
                ),
                k1,
            )
            for ax_i in right_axes[1:]:
                x1 = jax.lax.add(
                    jax.lax.mul(x1, jnp.uint32(shape[ax_i] & 0xFFFFFFFF)),
                    jax.lax.broadcasted_iota(
                        jnp.uint32, shape, ax_i, out_sharding=out_sharding
                    ),
                )
        else:
            x1 = jax.lax.broadcast_in_dim(k1, shape, (), out_sharding=out_sharding)

    k2 = jax.lax.bitwise_xor(
        jax.lax.bitwise_xor(k0, k1), jnp.uint32(_THREEFRY2X32_PARITY)
    )
    ks = (k0, k1, k2)
    for round_idx in range(_THREEFRY2X32_ROUNDS):
        x0 = jax.lax.add(x0, x1)
        x1 = jax.lax.bitwise_xor(_rotl32(x1, _THREEFRY2X32_ROTS[round_idx & 7]), x0)
        if (round_idx + 1) % 4 == 0:
            inj = (round_idx + 1) // 4
            x0 = jax.lax.add(x0, ks[inj % 3])
            x1 = jax.lax.add(jax.lax.add(x1, ks[(inj + 1) % 3]), jnp.uint32(inj))
    return x0


_threefry_u32_from_words_jit = jax.jit(
    _threefry_u32_from_words_impl, static_argnums=(1, 2)
)


def _elementwise_threefry_u32(
    key: jax.Array,
    shape: tuple[int, ...],
    *,
    like: Any = None,
) -> jax.Array:
    """Return elementwise ``uint32`` Threefry-2x32 samples via a shape-cached JIT kernel."""
    out_sharding = _explicit_iota_sharding(like, shape)
    return _threefry_u32_from_words_jit(_key_to_words(key), shape, out_sharding)


def _uniform_f32_from_words_impl(
    key_words: jax.Array,
    shape: tuple[int, ...],
    out_sharding: Any = None,
) -> jax.Array:
    bits = _threefry_u32_from_words_impl(key_words, shape, out_sharding)
    u = jax.lax.bitwise_or(
        jax.lax.shift_right_logical(bits, jnp.uint32(9)), jnp.uint32(0x3F800000)
    )
    return jax.lax.sub(jax.lax.bitcast_convert_type(u, jnp.float32), jnp.float32(1.0))


_uniform_f32_from_words_jit = jax.jit(
    _uniform_f32_from_words_impl, static_argnums=(1, 2)
)


def _elementwise_uniform_f32(
    key: jax.Array,
    shape: tuple[int, ...],
    *,
    like: Any = None,
) -> jax.Array:
    """Return elementwise ``float32`` samples in ``[0, 1)`` using Threefry-2x32."""
    out_sharding = _explicit_iota_sharding(like, shape)
    return _uniform_f32_from_words_jit(_key_to_words(key), shape, out_sharding)


@partial(jax.jit, static_argnums=(2,))
def _stochastic_round_bf16_from_words_jit(
    x: jax.Array,
    key_words: jax.Array,
    out_sharding: Any = None,
) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    noise = jax.lax.bitwise_and(
        _threefry_u32_from_words_impl(key_words, x_f32.shape, out_sharding),
        jnp.uint32(0xFFFF),
    )
    x_u32 = jax.lax.bitcast_convert_type(x_f32, jnp.uint32)
    abs_u32 = jax.lax.bitwise_and(x_u32, jnp.uint32(0x7FFFFFFF))
    is_special = jax.lax.ge(abs_u32, jnp.uint32(0x7F800000))
    noise = jax.lax.select(is_special, jax.lax.full_like(noise, jnp.uint32(0)), noise)
    x_u32 = jax.lax.select(
        jax.lax.gt(abs_u32, jnp.uint32(0x7F800000)),
        jax.lax.bitwise_or(x_u32, jnp.uint32(0x00400000)),
        x_u32,
    )
    rounded = jax.lax.bitwise_and(jax.lax.add(x_u32, noise), jnp.uint32(0xFFFF0000))
    return jax.lax.bitcast_convert_type(rounded, jnp.float32).astype(jnp.bfloat16)


def _stochastic_round_bf16(x: jax.Array, key: jax.Array) -> jax.Array:
    """Stochastic rounding from FP32 -> BF16 via uint32 bit manipulation.

    A finite value rounds away from zero with probability equal to its distance
    from the truncated BF16 value, in units of the BF16 spacing. Exactly
    representable values, signed zeros, and infinities are unchanged. Finite
    values above the largest finite BF16 value treat infinity as the next
    representable value, so they may round to infinity.

    Infinities receive no noise, so the mask (& 0xFFFF0000) keeps their
    encoding. A NaN whose payload lies only in the discarded low bits would
    truncate to infinity; setting the quiet bit keeps every NaN a NaN.

    Uses elementwise ``uint32`` Threefry-2x32 so the rounding stays integer-typed
    and fuses per leaf without cross-leaf GPU horizontal-fusion HBM spikes.
    """
    if x.dtype == jnp.bfloat16:
        return x

    out_sharding = _explicit_iota_sharding(x, x.shape)
    return _stochastic_round_bf16_from_words_jit(x, _key_to_words(key), out_sharding)


def _store_float_leaf(
    x_f32: jax.Array,
    target_dtype: Any,
    *,
    key: jax.Array | None = None,
    stochastic: bool = False,
    preserve_complex: bool = True,
    reference: Any | None = None,
) -> jax.Array:
    """Store one floating or complex leaf into ``target_dtype``.

    Complex leaves promote to ``complex64`` when ``preserve_complex=True`` and
    ``target_dtype`` is real. For ``bfloat16`` targets, ``stochastic=True``
    applies integer-ALU stochastic rounding and requires ``key is not None``.
    """
    canonical = jnp.dtype(target_dtype)
    if (
        preserve_complex
        and jnp.issubdtype(x_f32.dtype, jnp.complexfloating)
        and not jnp.issubdtype(canonical, jnp.complexfloating)
    ):
        stored = x_f32.astype(jnp.complex64)
    elif canonical == jnp.dtype(jnp.bfloat16):
        if stochastic:
            if key is None:
                raise ValueError(
                    "_store_float_leaf requires a PRNG key when stochastic=True "
                    "for bfloat16 storage."
                )
            stored = _stochastic_round_bf16(x_f32, key)
        else:
            stored = x_f32.astype(jnp.bfloat16)
    else:
        stored = x_f32.astype(canonical)
    return _with_sharding(stored, reference)


def _widen_bf16_exact(bf16_hi: jax.Array) -> jax.Array:
    """Widen BF16 to FP32 via uint16 -> uint32 << 16 bitcast.

    Bit-shifting prevents XLA from eliding ``f32 -> bf16 -> f32`` when
    computing the residual ``x_f32 - widen(bf16(x_f32))``.
    """
    hi_u16 = jax.lax.bitcast_convert_type(bf16_hi, jnp.uint16)
    hi_u32 = hi_u16.astype(jnp.uint32) << jnp.uint32(16)
    return jax.lax.bitcast_convert_type(hi_u32, jnp.float32)


def _half_shifted_log_ulp(bf16_hi: jax.Array) -> jax.Array:
    """Return half-shifted log2-ULP ``ls`` in ``[-134, 119]`` for BF16 values."""
    hi_u16 = jax.lax.bitcast_convert_type(bf16_hi, jnp.uint16)
    exp = (hi_u16.astype(jnp.int32) >> jnp.int32(7)) & jnp.int32(0xFF)
    # Clamp exponent 255 (Inf/NaN) so power-of-two scaling stays finite on masked lanes.
    exp_safe = jnp.minimum(exp, jnp.int32(254))
    log_ulp = jnp.where(
        exp_safe == jnp.int32(0), jnp.int32(-133), exp_safe - jnp.int32(134)
    )
    return log_ulp - jnp.int32(1)


def _exp2_int32(k: jax.Array) -> jax.Array:
    """Exact ``2**k`` in FP32 for integer ``k`` in ``[-126, 127]``."""
    bits = (k + jnp.int32(127)).astype(jnp.uint32) << jnp.uint32(23)
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def _split_rounding_args(
    value: jax.Array, stochastic: bool, key: jax.Array | None
) -> tuple[jax.Array | None, Any]:
    if not stochastic:
        return None, None
    if key is None:
        raise ValueError("Stochastic split rounding requires a PRNG key.")
    return _key_to_words(key), _explicit_iota_sharding(value, value.shape)


def _split_bf16_int8_encode_impl(
    x_f32: jax.Array,
    *,
    key_words: jax.Array | None,
    out_sharding: Any = None,
) -> tuple[jax.Array, jax.Array]:
    x = jnp.asarray(x_f32, dtype=jnp.float32)
    bf16_hi = x.astype(jnp.bfloat16)
    bits = jax.lax.bitcast_convert_type(x, jnp.int32)
    hi = jax.lax.bitcast_convert_type(bf16_hi, jnp.uint16).astype(jnp.int32)
    mag = hi & 0x7FFF
    finite = mag < 0x7F80
    # The discarded bits count FP32 spacings from the nearest BF16 value.
    # On a carry into a new normal exponent, one half-ULP spans twice as
    # many spacings. The minimum normal shares its spacing with subnormals.
    residual = bits - (hi << 16)
    carry = (residual < 0) & ((mag & 0x7F) == 0) & (mag >= 0x100)
    units = jnp.where(bits < 0, -residual, residual)
    z = units.astype(jnp.float32) * jnp.where(
        carry, jnp.float32(127 / 65536), jnp.float32(127 / 32768)
    )

    if key_words is not None:
        u = _uniform_f32_from_words_impl(key_words, z.shape, out_sharding)
        floor_z = jnp.floor(z)
        frac = z - floor_z
        q_f32 = floor_z + (u < frac).astype(jnp.float32)
    else:
        q_f32 = jnp.sign(z) * jnp.floor(jnp.abs(z) + jnp.float32(0.5))

    int8_lo = jnp.where(finite, q_f32, jnp.float32(0.0)).astype(jnp.int8)
    return bf16_hi, int8_lo


_split_bf16_int8_encode_kernel = jax.jit(
    _split_bf16_int8_encode_impl, static_argnames=("out_sharding",)
)


def split_bf16_int8_encode(
    x_f32: jax.Array,
    *,
    stochastic: bool = False,
    key: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Encode an FP32 array into ``(bf16_hi, int8_lo)`` half-shifted ULP storage.

    ``stochastic=False`` applies round-half-away-from-zero matching FlashOptim's
    error-compensation code (ECC). ``stochastic=True`` applies unbiased
    stochastic residual rounding matching HeavyBall's ``_ULPState``.
    When the BF16 high part is non-finite, preserve it and zero the residual.
    """
    words, sharding = _split_rounding_args(x_f32, stochastic, key)
    bf16_hi, int8_lo = _split_bf16_int8_encode_kernel(
        x_f32, key_words=words, out_sharding=sharding
    )
    return _with_sharding(bf16_hi, x_f32), _with_sharding(int8_lo, x_f32)


def _split_bf16_int8_decode_impl(bf16_hi: jax.Array, int8_lo: jax.Array) -> jax.Array:
    hi_u32 = jax.lax.bitcast_convert_type(bf16_hi, jnp.uint16).astype(
        jnp.uint32
    ) << jnp.uint32(16)
    hi_i32 = hi_u32.astype(jnp.int32)
    mask = hi_i32 >> jnp.int32(31)
    mag = hi_i32 & jnp.int32(0x7FFFFFFF)
    hi_s = (mag ^ mask) - mask

    lo_i32 = int8_lo.astype(jnp.int32)
    # Subtracting from a normal power of 2 >= 2^-125 crosses into the lower
    # exponent decade where FP32 ULPs are half as wide (65536 vs 32768 per 2^ls).
    double_ulp = (
        ((mag & jnp.int32(0x007F0000)) == jnp.int32(0))
        & (mag >= jnp.int32(0x01000000))
        & ((hi_i32 ^ lo_i32) < jnp.int32(0))
    )
    # Exact fixed-point round(lo * 32768 / 127) or round(lo * 65536 / 127):
    # 0x00810204 = round(2^30 / 127) fits safely in int32 even at int8_lo == -128.
    prod = lo_i32 * jnp.int32(0x00810204)
    delta = (
        prod + jnp.where(double_ulp, jnp.int32(0x2000), jnp.int32(0x4000))
    ) >> jnp.where(double_ulp, jnp.int32(14), jnp.int32(15))

    out_s = hi_s + delta
    omask = out_s >> jnp.int32(31)
    out_u32 = (((out_s ^ omask) - omask) | (omask & jnp.int32(-2147483648))).astype(
        jnp.uint32
    )
    res_u32 = jnp.where(mag < jnp.int32(0x7F800000), out_u32, hi_u32)
    return jax.lax.bitcast_convert_type(res_u32, jnp.float32)


_split_bf16_int8_decode_kernel = jax.jit(_split_bf16_int8_decode_impl)


def split_bf16_int8_decode(bf16_hi: jax.Array, int8_lo: jax.Array) -> jax.Array:
    """Decode ``(bf16_hi, int8_lo)`` back to 24-bit FP32 via exact integer bit math.

    Operates purely on IEEE-754 sign-magnitude bit patterns so subnormal values
    (down to ``2^-149``) never flush under CPU/GPU DAZ/FTZ and the op count stays
    small enough for XLA GPU to rematerialize ``SplitCodec`` moments across
    ``make_train_step``'s finite-update barrier without FP32 HBM spills.
    """
    return _with_sharding(_split_bf16_int8_decode_kernel(bf16_hi, int8_lo), bf16_hi)


@partial(jax.jit, static_argnums=(4,))
def _split_bf16_int8_add_update_kernel(
    bf16_hi: jax.Array,
    int8_lo: jax.Array,
    delta: jax.Array,
    key_words: jax.Array | None,
    out_sharding: Any = None,
) -> tuple[jax.Array, jax.Array]:
    delta = jnp.asarray(delta, dtype=jnp.float32)
    updated = _split_bf16_int8_decode_impl(bf16_hi, int8_lo) + delta
    hi, lo = _split_bf16_int8_encode_impl(
        updated, key_words=key_words, out_sharding=out_sharding
    )
    # A saturated residual can decode to a tie whose nearest BF16 is the
    # other neighbour. Stochastic re-encoding can also move an idle residual.
    keep = delta == 0
    return jnp.where(keep, bf16_hi, hi), jnp.where(keep, int8_lo, lo)


def split_bf16_int8_add_update(
    bf16_hi: jax.Array,
    int8_lo: jax.Array,
    delta: jax.Array,
    *,
    stochastic: bool = False,
    key: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Leaf-local decode -> FP32 add -> re-encode for split BF16+INT8 storage."""
    words, sharding = _split_rounding_args(bf16_hi, stochastic, key)
    next_hi, next_lo = _split_bf16_int8_add_update_kernel(
        bf16_hi, int8_lo, delta, words, sharding
    )
    return _with_sharding(next_hi, bf16_hi), _with_sharding(next_lo, int8_lo)
