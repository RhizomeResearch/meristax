"""Sums over the input vectors of one weight, in bounded memory. Pure functions of arrays."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec

from ._collector_rt import add_u64, count_true


@jtu.register_dataclass
@dataclass(frozen=True)
class InputSums:
    """Running sums over input vectors ``x``, and optionally reference vectors ``r``.

    The split 64-bit counters track included vectors, nonfinite vectors, included zero
    vectors, excluded vectors, included vectors with an explicit mask, and differences
    in validity between paired streams.
    """

    gram: Any  # sum of x xᵀ
    cross: Any  # sum of x (r - x)ᵀ
    reference_sum: Any
    square_sum: Any
    x_sum: Any
    abs_sum: Any
    abs_max: Any
    minimum: Any
    maximum: Any
    counts: Any


REDUCTIONS: dict[str, Literal["sum", "max", "min"]] = {
    "gram": "sum",
    "cross": "sum",
    "reference_sum": "sum",
    "square_sum": "sum",
    "x_sum": "sum",
    "abs_sum": "sum",
    "abs_max": "max",
    "minimum": "min",
    "maximum": "max",
}


def merge_sums(a: InputSums, b: InputSums) -> InputSums:
    xp = jnp if isinstance(a.counts, jax.Array) else np
    combine = {"sum": xp.add, "max": xp.maximum, "min": xp.minimum}
    merged = {
        name: None
        if getattr(a, name) is None
        else combine[reduction](getattr(a, name), getattr(b, name))
        for name, reduction in REDUCTIONS.items()
    }
    return InputSums(**merged, counts=add_u64(a.counts, b.counts))


merge_on_device = jax.jit(merge_sums)

# Returns ``(groups, count, features)`` vectors from an index of the second axis on, and
# whether a mask keeps each of them.
type _VectorReader = Callable[[jax.Array, int], tuple[jax.Array, jax.Array]]


@dataclass(frozen=True)
class PatchLayout:
    """Which input positions a zero-padded convolution reads for each output position.

    It reads an input with ``input_dilation - 1`` zeros between neighbours. A negative
    padding removes positions.
    """

    kernel_size: tuple[int, ...]
    stride: tuple[int, ...]
    dilation: tuple[int, ...]
    padding: str | tuple[tuple[int, int], ...]
    input_dilation: tuple[int, ...]

    @classmethod
    def of(cls, conv: eqx.nn.Conv | eqx.nn.ConvTranspose) -> PatchLayout:
        stride, input_dilation = tuple(conv.stride), (1,) * conv.num_spatial_dims
        padding = conv.padding
        if isinstance(conv, eqx.nn.ConvTranspose):
            # Its kernel slides by one over an input that its stride spreads out.
            stride, input_dilation = input_dilation, stride
            padding = conv._padding_transpose()
        if not isinstance(padding, str):
            padding = tuple((low, high) for low, high in padding)
        return cls(
            tuple(conv.kernel_size),
            stride,
            tuple(conv.dilation),
            padding,
            input_dilation,
        )

    @property
    def is_pointwise(self) -> bool:
        unpadded = isinstance(self.padding, str) or not any(map(any, self.padding))
        steps = {*self.kernel_size, *self.stride, *self.input_dilation}
        return unpadded and steps == {1}

    def reader(
        self, x: jax.Array, valid: jax.Array | None, groups: int
    ) -> tuple[int, _VectorReader]:
        """Return the number of patches per group of *x*, and their reader.

        *x* has shape ``(examples, channels, *size)``. Patches are gathered by index, so
        that a chunk may start at any position and large images never exist unfolded.
        """
        examples, channels, *size = x.shape
        extent = [
            (kernel - 1) * dilation + 1
            for kernel, dilation in zip(self.kernel_size, self.dilation, strict=True)
        ]
        padding = self.padding
        if isinstance(padding, str):
            padding = jax.lax.padtype_to_pads(size, extent, self.stride, padding)
        output_size = [
            max(0, ((length - 1) * spread + 1 + low + high - span) // stride + 1)
            for length, spread, (low, high), span, stride in zip(
                size, self.input_dilation, padding, extent, self.stride, strict=True
            )
        ]
        num_positions, num_pixels = math.prod(output_size), math.prod(size)
        kernel_offsets = np.indices(self.kernel_size).reshape(len(size), -1)
        # The images of a group follow each other along the last axis.
        pixels = x.reshape(groups, -1, channels, num_pixels)
        pixels = jnp.moveaxis(pixels, 2, 1).reshape(groups, channels, -1)

        def _read(start: jax.Array, count: int) -> tuple[jax.Array, jax.Array]:
            image, position = jnp.divmod(start + jnp.arange(count), num_positions)
            inside = jnp.ones((count, kernel_offsets.shape[1]), dtype=jnp.bool_)
            index = jnp.zeros(inside.shape, dtype=jnp.int32)
            for axis, corner in enumerate(jnp.unravel_index(position, output_size)):
                coordinate = (
                    corner[:, None] * self.stride[axis]
                    + kernel_offsets[axis] * self.dilation[axis]
                    - padding[axis][0]
                )
                pixel, offset = jnp.divmod(coordinate, self.input_dilation[axis])
                inside &= (offset == 0) & (pixel >= 0) & (pixel < size[axis])
                index = index * size[axis] + pixel
            index = jnp.where(inside, index + image[:, None] * num_pixels, 0)
            patches = jnp.where(inside, pixels[:, :, index], 0)
            keep = jnp.ones((groups, count), dtype=jnp.bool_)
            if valid is not None:
                flags = valid.reshape(groups, -1)[:, index]
                keep = jnp.all(flags | ~inside, axis=-1)
            return jnp.moveaxis(patches, 1, 2).reshape(groups, count, -1), keep

        return examples // groups * num_positions, _read


def _vector_reader(
    x: jax.Array, valid: jax.Array | None, groups: int
) -> tuple[int, _VectorReader]:
    """Return the number of vectors per group of *x*, along its last axis, and their reader."""
    vectors = x.reshape(groups, -1, x.shape[-1])
    flags = None if valid is None else valid.reshape(groups, -1)

    def _read(start: jax.Array, count: int) -> tuple[jax.Array, jax.Array]:
        chunk = jax.lax.dynamic_slice_in_dim(vectors, start, count, axis=1)
        if flags is None:
            return chunk, jnp.ones((groups, count), dtype=jnp.bool_)
        return chunk, jax.lax.dynamic_slice_in_dim(flags, start, count, axis=1)

    return vectors.shape[1], _read


@dataclass(frozen=True)
class InputReducer:
    """Reduce the inputs of one weight to :class:`InputSums`, in chunks of bounded size.

    ``features`` is the length of the vectors that the weight multiplies. Only the
    requested statistics have accumulators. At most ``chunk_bytes`` of vectors per
    stream exist in ``float32`` at a time, or one vector if it exceeds that limit.
    """

    features: int
    stats: frozenset[str]
    chunk_bytes: int
    layout: PatchLayout | None = None

    def num_bytes(self, *, paired: bool) -> int:
        """Return the size of the sums, including the split 64-bit counters."""
        full = "hessian_full" in self.stats
        matrices = full + paired
        vectors = (
            2 * full
            + ("hessian_diag" in self.stats)
            + ("act_abs_max" in self.stats)
            + 2 * ("act_minmax" in self.stats)
            + paired
        )
        return 6 * 8 + 4 * self.features * (matrices * self.features + vectors)

    def empty(self, *, paired: bool) -> InputSums:
        """Return the sums over no vectors."""
        full = "hessian_full" in self.stats
        zeros = jnp.zeros(self.features, dtype=jnp.float32)
        matrix = (
            jnp.zeros((self.features, self.features), dtype=jnp.float32)
            if full or paired
            else None
        )
        return InputSums(
            gram=matrix if full else None,
            cross=matrix if paired else None,
            reference_sum=zeros if paired else None,
            square_sum=zeros if "hessian_diag" in self.stats else None,
            x_sum=zeros if full else None,
            abs_sum=zeros if full else None,
            abs_max=zeros if "act_abs_max" in self.stats else None,
            minimum=jnp.full_like(zeros, jnp.inf)
            if "act_minmax" in self.stats
            else None,
            maximum=jnp.full_like(zeros, -jnp.inf)
            if "act_minmax" in self.stats
            else None,
            counts=jnp.zeros((6, 2), dtype=jnp.uint32),
        )

    def _reader(
        self, x: jax.Array, valid: jax.Array | None, groups: int
    ) -> tuple[int, _VectorReader]:
        if self.layout is None:
            return _vector_reader(x, valid, groups)
        if self.layout.is_pointwise:
            return _vector_reader(jnp.moveaxis(x, 1, -1), valid, groups)
        return self.layout.reader(x, valid, groups)

    def observe(
        self,
        x: jax.Array,
        valid: jax.Array | None = None,
        reference: jax.Array | None = None,
        reference_valid: jax.Array | None = None,
    ) -> InputSums:
        """Reduce inputs of shape ``(examples, *event_shape)``.

        *valid* has the same shape without the feature axis. A patch counts if every
        position it covers does. *reference* holds what the same weight receives for the
        same examples in another model. The two streams must agree on valid rows.
        """
        if reference is not None and (
            reference.shape != x.shape or (valid is None) != (reference_valid is None)
        ):
            raise ValueError(
                "Paired streams require matching shapes and validity masks."
            )
        if x.size == 0:
            return self.empty(paired=reference is not None)
        # Each chunk takes some positions of all examples, which keeps an example axis that
        # is sharded over devices whole. Only if one position is too much already, several
        # examples count as positions of one.
        max_vectors = max(1, self.chunk_bytes // (4 * self.features))
        examples = x.shape[0]
        groups = next(
            n for n in range(min(examples, max_vectors), 0, -1) if examples % n == 0
        )
        total, read = self._reader(x, valid, groups)
        if total == 0:
            return self.empty(paired=reference is not None)
        count = min(total, max_vectors // groups)
        read_reference = None
        if reference is not None:
            read_reference = self._reader(reference, reference_valid, groups)[1]

        def _chunk(start: jax.Array) -> InputSums:
            # The last chunk reads some vectors again, to have the size of the others.
            first = jnp.minimum(start, total - count)
            is_new = first + jnp.arange(count) >= start
            x, keep = read(first, count)
            x = x.astype(jnp.float32)
            finite = jnp.all(jnp.isfinite(x), axis=-1)
            r = None
            mismatch = jnp.zeros_like(keep)
            if read_reference is not None:
                r, ref_keep = read_reference(first, count)
                r = r.astype(jnp.float32)
                if valid is not None:
                    mismatch = is_new & (keep != ref_keep)
                    keep &= ref_keep
                finite &= jnp.all(jnp.isfinite(r), axis=-1)
            used = is_new & keep & finite
            flags = (
                used,
                is_new & keep & ~finite,
                used & ~jnp.any(x != 0, axis=-1),
                is_new & ~keep,
                used if valid is not None else jnp.zeros_like(used),
                mismatch,
            )
            return dataclasses.replace(
                _sum_vectors(x, r, used, stats=self.stats),
                counts=jnp.stack([count_true(flag) for flag in flags]),
            )

        if count == total:
            return _chunk(jnp.int32(0))

        def _add_chunk(i: jax.Array, sums: InputSums) -> InputSums:
            return merge_sums(sums, _chunk(i * count))

        # Under shard_map the initial carry must vary over the same axes as x.
        empty = self.empty(paired=reference is not None)
        zero = 0 * jnp.sum(jnp.isnan(x), dtype=jnp.uint32)
        initial = jax.tree.map(lambda leaf: leaf + zero.astype(leaf.dtype), empty)
        return jax.lax.fori_loop(0, (total + count - 1) // count, _add_chunk, initial)

    def merge(self, a: InputSums, b: InputSums) -> InputSums:
        return merge_sums(a, b)


def _sum_vectors(
    x: jax.Array, r: jax.Array | None, used: jax.Array, *, stats: frozenset[str]
) -> InputSums:
    """Sum over the vectors that are *used*, without counting them."""

    axes = (0, 1)
    where = used[..., None]
    # Explicitly sharded examples leave the sharding of the product open.
    replicated = NamedSharding(jax.typeof(x).sharding.mesh, PartitionSpec())
    _product = functools.partial(
        jnp.tensordot,
        axes=(axes, axes),
        precision=jax.lax.Precision.HIGHEST,
        out_sharding=replicated,
    )

    def _unshard(vector: jax.Array) -> jax.Array:
        # Explicitly sharded features would otherwise leave each sum sharded as well.
        return jax.reshard(vector, replicated) if replicated.mesh.axis_names else vector

    x = jnp.where(where, x, 0)
    cross = reference_sum = None
    if r is not None:
        r = jnp.where(where, r, 0)
        cross = _product(x, r - x)
        reference_sum = _unshard(jnp.sum(r, axis=axes))
    magnitudes = jnp.abs(x)
    full = "hessian_full" in stats
    return InputSums(
        gram=_product(x, x) if full else None,
        cross=cross,
        reference_sum=reference_sum,
        square_sum=_unshard(jnp.sum(x * x, axis=axes))
        if "hessian_diag" in stats
        else None,
        x_sum=_unshard(jnp.sum(x, axis=axes)) if full else None,
        abs_sum=_unshard(jnp.sum(magnitudes, axis=axes)) if full else None,
        abs_max=_unshard(jnp.max(magnitudes, axis=axes))
        if "act_abs_max" in stats
        else None,
        minimum=_unshard(jnp.min(x, axis=axes, where=where, initial=jnp.inf))
        if "act_minmax" in stats
        else None,
        maximum=_unshard(jnp.max(x, axis=axes, where=where, initial=-jnp.inf))
        if "act_minmax" in stats
        else None,
        counts=None,
    )


__all__ = [
    "REDUCTIONS",
    "InputReducer",
    "InputSums",
    "PatchLayout",
    "merge_on_device",
    "merge_sums",
]
