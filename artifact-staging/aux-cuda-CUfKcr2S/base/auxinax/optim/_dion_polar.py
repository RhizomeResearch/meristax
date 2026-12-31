"""Standard and restarted Gram Newton–Schulz for Dion's selected submatrix."""

import math
from functools import partial
from importlib import import_module
from importlib.util import find_spec
from typing import Literal

import jax
import jax.numpy as jnp

from auxinax.utils import _scaled_array_l2_norm

PolarDType = Literal["float32", "float16"]

_TRITON_MODULE = "jax.experimental.pallas.triton"

# Microsoft Dion's standard FP32 replay normalizes the input with a 1.02 safety factor.
_STANDARD_COEFFICIENTS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)

# Dao-AILab/gram-newton-schulz applies the 1.05 safeguard to each polynomial.
_GRAM_COEFFICIENTS = tuple(
    (a / 1.05, b / 1.05**3, c / 1.05**5)
    for a, b, c in (
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    )
)


def _dense_product(a, b, addend=None, *, alpha=1.0, beta=0.0):
    product = jnp.matmul(a, b, precision="highest", preferred_element_type=jnp.float32)
    value = alpha * product
    if addend is not None:
        value = value + beta * addend.astype(jnp.float32)
    rounded = value.astype(a.dtype)
    # XLA can elide the FP16 round-trip when a Gram factor feeds several
    # contractions. Each polynomial in the reference starts from its rounded input.
    return jax.lax.optimization_barrier(rounded) if a.dtype == jnp.float16 else rounded


def _triangle_product(a, bt, addend=None, *, alpha=1.0, beta=0.0, interpret=False):
    """Launch one CTA per lower-triangular tile and write its transposed partner."""
    from jax.experimental import pallas as pl

    pt = import_module(_TRITON_MODULE)
    n, k = a.shape
    # Wider tiles reuse both inputs once enough independent tiles remain
    # to fill the GPU. Keep a finer triangular grid for small matrices.
    tile, block_k = (32, 32) if n >= 1024 else (16, 64)
    tiles = math.ceil(n / tile)
    precision = (
        jax.lax.DotAlgorithmPreset.TF32_TF32_F32_X3
        if a.dtype == jnp.float32 and not interpret
        else jax.lax.Precision.HIGHEST
    )

    def kernel(a_ref, bt_ref, *refs):
        out_ref = refs[-1]
        pid = pl.program_id(0)
        tile_i = ((jnp.sqrt(8.0 * pid + 1) - 1) * 0.5).astype(jnp.int32)
        # The floating root can round up immediately below a triangular boundary.
        tile_i -= (tile_i * (tile_i + 1) // 2 > pid).astype(jnp.int32)
        tile_j = pid - tile_i * (tile_i + 1) // 2
        i = tile_i * tile + jnp.arange(tile)
        j = tile_j * tile + jnp.arange(tile)

        def accumulate(block, acc):
            h = block * block_k + jnp.arange(block_k)
            left = pt.load(
                a_ref.at[i[:, None], h[None, :]],
                mask=(i[:, None] < n) & (h[None, :] < k),
                other=0,
            )
            right = pt.load(
                bt_ref.at[j[:, None], h[None, :]],
                mask=(j[:, None] < n) & (h[None, :] < k),
                other=0,
            )
            return acc + pt.dot(left, right, trans_b=True, precision=precision)

        acc = jax.lax.fori_loop(
            0, math.ceil(k / block_k), accumulate, jnp.zeros((tile, tile), jnp.float32)
        )
        mask = (i[:, None] < n) & (j[None, :] < n)
        value = alpha * acc
        if addend is not None:
            value = value + beta * pt.load(
                refs[0].at[i[:, None], j[None, :]], mask=mask, other=0
            ).astype(jnp.float32)
        # Diagonal tiles have no partner. Mirror their own lower half exactly.
        value = jnp.where(
            (tile_i == tile_j) & (i[:, None] < j[None, :]), value.T, value
        ).astype(a.dtype)
        pt.store(out_ref.at[i[:, None], j[None, :]], value, mask=mask)
        pt.store(
            out_ref.at[j[:, None], i[None, :]],
            value.T,
            mask=mask.T & (tile_i != tile_j),
        )

    inputs = (a, bt) if addend is None else (a, bt, addend)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(
            (n, n), a.dtype, manual_axis_type=jax.typeof(a).mat
        ),
        grid=(tiles * (tiles + 1) // 2,),
        compiler_params=pt.CompilerParams(num_warps=2),
        name="dion_symmetric_gemm",
        interpret=interpret,
    )(*inputs)


def _symmetric_product(a, b, addend=None, *, gram=False, alpha=1.0, beta=0.0, kernels):
    def dense(a, b, addend):
        return _dense_product(a, b.T if gram else b, addend, alpha=alpha, beta=beta)

    # Keep global matrix contractions partitionable. A shard_map over independent
    # matrices can run the triangular kernel locally on every device.
    mesh = jax.typeof(a).sharding.mesh
    global_mesh = mesh.size > 1 and (mesh.auto_axes or mesh.explicit_axes)
    if not kernels or a.shape[0] < 256 or global_mesh:
        return dense(a, b, addend)
    # CUDA reports major.minor, while ROCm reports architecture names such as gfx942.
    capability = getattr(jax.local_devices()[0], "compute_capability", "")
    major = str(capability).partition(".")[0]
    if not major.isdecimal() or int(major) < 8 or find_spec(_TRITON_MODULE) is None:
        return dense(a, b, addend)
    return jax.lax.platform_dependent(
        # In a Gram product b is already the transposed RHS representation.
        # All other RHS operands are mirrored square polynomials in the Gram matrix.
        a,
        b,
        addend,
        cuda=partial(_triangle_product, alpha=alpha, beta=beta),
        default=dense,
    )


def dion_polar(x, eps, *, use_gram, kernels, dtype):
    tall = x.shape[0] > x.shape[1]
    x = x.T if tall else x
    safety = 1.0 if use_gram else 1.02
    norm, scale = _scaled_array_l2_norm(x)
    x = ((x * scale) / (safety * norm + eps * scale)).astype(dtype)
    sym = partial(_symmetric_product, kernels=kernels)
    coefficients = _GRAM_COEFFICIENTS if use_gram else _STANDARD_COEFFICIENTS

    if use_gram and x.shape[0] < x.shape[1]:
        # Alg. 3 resets after iteration two. Bound roundoff by rebuilding the Gram
        # matrix from the rectangular iterate at the start of each segment.
        eye = jnp.eye(x.shape[0], dtype=x.dtype)
        for segment in (coefficients[:2], coefficients[2:]):
            r = sym(x, x, gram=True)
            q = None
            for i, (a, b, c) in enumerate(segment):
                z = sym(r, r, r, alpha=c, beta=b)
                q = z + a * eye if q is None else sym(q, z, q, beta=a)
                if i + 1 < len(segment):
                    rz = sym(r, z, r, beta=a)
                    r = sym(z, rz, rz, beta=a)
            x = _dense_product(q, x)
    else:
        for a, b, c in coefficients:
            r = sym(x, x, gram=True)
            z = sym(r, r, r, alpha=c, beta=b)
            x = _dense_product(z, x, x, beta=a)
    result = x.T if tall else x
    return result.astype(jnp.float32)
