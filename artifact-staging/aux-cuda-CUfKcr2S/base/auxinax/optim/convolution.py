"""Convolution kernel layouts and groupwise matrix views."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax

from auxinax.utils import _map_with_keys

from ._tensor_factors import auto_partition_matrix_update


@dataclass(frozen=True)
class ConvLayout:
    """Stored kernel axes; remaining axes are spatial, in storage order.

    Equinox stores both Conv and ConvTranspose as (O, I/groups, *spatial).
    For (I, O/groups, *spatial) use input_axis=0, output_axis=1, packed_axis="input".
    A flatten view has one (output, input × taps) matrix per group.
    """

    input_axis: int = 1
    output_axis: int = 0
    groups: int = 1
    packed_axis: Literal["input", "output"] = "output"
    mode: Literal["fourier", "flatten"] = "fourier"
    target_rms: float = 0.2

    def __post_init__(self):
        for name in ("input_axis", "output_axis", "groups"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer.")
        if self.groups < 1 or self.packed_axis not in ("input", "output"):
            raise ValueError("Invalid group count or packed channel axis.")
        if self.mode not in ("flatten", "fourier"):
            raise ValueError("Convolution mode must be flatten or fourier.")
        if not math.isfinite(self.target_rms) or self.target_rms <= 0:
            raise ValueError("target_rms must be positive and finite.")

    def grouped_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        """Shape in (group, output, input, *spatial) order."""
        n = len(shape)
        if not 3 <= n <= 5 or min(shape) < 1:
            raise ValueError(
                f"Expected a nonempty 1D, 2D or 3D convolution kernel, got {shape}."
            )
        if not all(-n <= axis < n for axis in (self.input_axis, self.output_axis)):
            raise ValueError("Convolution channel axis out of bounds.")
        i, o = self.input_axis % n, self.output_axis % n
        if i == o:
            raise ValueError("Convolution input and output axes must be distinct.")
        rows, cols = shape[o], shape[i]
        if (rows if self.packed_axis == "output" else cols) % self.groups:
            raise ValueError("Packed channel count must be divisible by groups.")
        return (
            self.groups,
            rows // self.groups if self.packed_axis == "output" else rows,
            cols // self.groups if self.packed_axis == "input" else cols,
            *(size for axis, size in enumerate(shape) if axis not in (i, o)),
        )

    def group(self, x: jax.Array) -> jax.Array:
        g, o, i, *s = self.grouped_shape(x.shape)
        x = jnp.moveaxis(x, (self.output_axis, self.input_axis), (0, 1))
        if self.packed_axis == "input":
            return x.reshape(o, g, i, *s).swapaxes(0, 1)
        return x.reshape(g, o, i, *s)

    def ungroup(self, x: jax.Array, shape: tuple[int, ...]) -> jax.Array:
        g, o, i, *s = self.grouped_shape(shape)
        x = x.reshape(g, o, i, *s)
        if self.packed_axis == "input":
            x = x.swapaxes(0, 1).reshape(o, g * i, *s)
        else:
            x = x.reshape(g * o, i, *s)
        return jnp.moveaxis(x, (0, 1), (self.output_axis, self.input_axis))

    def matrices(self, x: jax.Array) -> jax.Array:
        grouped = self.group(x)
        return grouped.reshape(*grouped.shape[:2], -1)


def equinox_convolution_spec(
    model: Any,
    *,
    mode: str = "fourier",
    pointwise: str = "delegate",
    target_rms: float = 0.2,
) -> Any:
    """Select actual Conv/ConvTranspose weights, ordinary matrices and fallback leaves."""
    import equinox as eqx

    from .dimension_numbers import (
        MatrixDimensionNumbers,
        _assign_layer_weight_spec,
        _map_default_matrix_leaf,
        _require_layer_attrs,
        _structural_layer_kind,
    )

    if mode not in ("fourier", "flatten", "delegate") or pointwise not in (
        "fourier",
        "flatten",
        "delegate",
    ):
        raise ValueError(
            "Expected fourier, flatten or delegate for convolution routing."
        )
    modules = (eqx.nn.Conv, eqx.nn.ConvTranspose, eqx.nn.Linear)

    def _module_spec(node: Any) -> Any:
        kind = _structural_layer_kind(node)
        if not isinstance(node, modules) and kind is None:
            return None
        if isinstance(node, eqx.nn.Linear) or kind == "linear":
            if kind == "linear":
                _require_layer_attrs(node, kind, ())
            return _assign_layer_weight_spec(
                node, lambda _: MatrixDimensionNumbers(1, 0)
            )
        if kind in ("conv", "conv_transpose"):
            _require_layer_attrs(node, kind, ("kernel_size", "groups"))
        selected = pointwise if math.prod(node.kernel_size) == 1 else mode
        if selected == "delegate":
            return _assign_layer_weight_spec(node, lambda _: None)
        layout = ConvLayout(groups=node.groups, mode=selected, target_rms=target_rms)
        return _assign_layer_weight_spec(node, lambda _: layout)

    return _map_default_matrix_leaf(
        model,
        lambda x: MatrixDimensionNumbers() if x.ndim == 2 else None,
        excluded_value=None,
        node_handler=_module_spec,
    )


def grouped_convolution(
    factory: Callable[[jax.Array], optax.GradientTransformation],
    layout: ConvLayout,
    *,
    key: jax.Array,
) -> optax.GradientTransformation:
    """Adapt a keyed single-matrix optimizer to one kernel (also usable in optax.partition).

    Each output group owns its optimizer state and random stream. The transform
    accepts a kernel or a masked tree of kernels sharing the same layout.
    """
    if layout.mode != "flatten":
        raise ValueError("grouped_convolution requires a flatten layout.")

    def init(params):
        keys = jax.random.split(key, layout.groups)
        matrices = jax.tree.map(layout.matrices, params)
        if jax.sharding.get_abstract_mesh().explicit_axes:
            # vmap requires a common partition on the mapped group axis, including its keys.
            group_axes = {
                jax.typeof(x).sharding.spec[0] for x in jax.tree.leaves(matrices)
            }
            if len(group_axes) == 1:
                keys = jax.sharding.reshard(
                    keys, jax.sharding.PartitionSpec(group_axes.pop())
                )
            elif len(group_axes) > 1:

                def replicate_groups(x):
                    spec = jax.typeof(x).sharding.spec
                    return jax.sharding.reshard(
                        x, jax.sharding.PartitionSpec(None, *spec[1:])
                    )

                matrices = jax.tree.map(replicate_groups, matrices)
        return _map_with_keys(lambda k, p: factory(k).init(p), keys, matrices)

    @auto_partition_matrix_update
    def update(updates, state, params=None):
        keys = jax.random.split(key, layout.groups)
        matrices = jax.tree.map(layout.matrices, updates)
        p = jax.tree.map(layout.matrices, params)
        deltas, state = _map_with_keys(
            lambda k, g, s, w: factory(k).update(g, s, w), keys, matrices, state, p
        )
        return jax.tree.map(
            lambda d, g: layout.ungroup(d, g.shape), deltas, updates
        ), state

    return optax.GradientTransformation(init, update)


def partition_convolutions(
    factory: Callable[[jax.Array], optax.GradientTransformation],
    specs: Any,
    *,
    fallback: optax.GradientTransformation,
    key: jax.Array,
) -> optax.GradientTransformationExtraArgs:
    """Route ConvLayout leaves to groupwise matrices, ordinary matrices to factory, and None to fallback.

    The factory takes a PRNG key and returns a matrix optimizer. Randomized
    optimizers can use that key for independent group streams.
    """
    from .dimension_numbers import MatrixDimensionNumbers, _is_dimension_numbers_leaf

    layouts = dict.fromkeys(
        d
        for d in jax.tree.leaves(specs, is_leaf=_is_dimension_numbers_leaf)
        if isinstance(d, ConvLayout)
    )
    keys = jax.random.split(key, len(layouts) + 1)
    transforms: dict[Hashable, optax.GradientTransformation] = {
        "matrix": factory(keys[0]),
        "fallback": fallback,
    }
    names = {layout: f"convolution_{index}" for index, layout in enumerate(layouts)}
    for layout, child_key in zip(layouts, keys[1:], strict=True):
        transforms[names[layout]] = grouped_convolution(factory, layout, key=child_key)

    def label(p, spec):
        if p is None or isinstance(p, optax.MaskedNode):
            return p
        if spec is None or jnp.iscomplexobj(p):
            return "fallback"
        if isinstance(spec, ConvLayout):
            spec.grouped_shape(p.shape)
            return names[spec]
        if isinstance(spec, MatrixDimensionNumbers) and p.ndim == 2:
            return "matrix"
        raise ValueError(
            "Expected a ConvLayout, an ordinary matrix, or a delegated leaf."
        )

    return optax.partition(
        transforms,
        lambda p: jax.tree.map(label, p, specs, is_leaf=_is_dimension_numbers_leaf),
    )


@lru_cache(maxsize=32)
def _small_dft(spatial):
    """Real matrix pair for the orthonormal rFFT and its inverse on a short kernel."""
    taps = math.prod(spatial)
    axes = tuple(range(1, len(spatial) + 1))
    basis = np.eye(taps).reshape(taps, *spatial)
    spectrum = np.fft.rfftn(basis, axes=axes, norm="ortho")
    bins = spectrum[0].size
    forward = np.concatenate(
        (spectrum.real.reshape(taps, bins), spectrum.imag.reshape(taps, bins)), axis=-1
    )
    complex_basis = np.concatenate((np.eye(bins), 1j * np.eye(bins))).reshape(
        2 * bins, *spectrum.shape[1:]
    )
    inverse = np.fft.irfftn(complex_basis, s=spatial, axes=axes, norm="ortho")
    return forward.astype(np.float32), inverse.reshape(2 * bins, taps).astype(
        np.float32
    )


def fourier_direction(
    layout: ConvLayout, momentum, polar, innovation=None, *, polar_args=()
):
    """Apply a channel-matrix rule on the critical real-FFT grid."""

    if jnp.iscomplexobj(momentum):
        raise ValueError("Fourier convolution requires a real-valued kernel.")

    @jax.default_matmul_precision("highest")
    def shape_direction(value, extra, args):
        spatial = layout.grouped_shape(value.shape)[3:]
        # Direct transforms avoid FFT launches for short kernels. Bound the basis by 27² complex entries.
        short = math.prod(spatial) <= 27

        def spectrum(x):
            kernel = layout.group(x).astype(jnp.float32)
            if short:
                forward, _ = _small_dft(spatial)
                real, imag = jnp.split(
                    kernel.reshape(*kernel.shape[:3], -1) @ forward, 2, axis=-1
                )
                return jnp.moveaxis(jax.lax.complex(real, imag), (1, 2), (-2, -1))
            axes = tuple(range(3, kernel.ndim))
            return jnp.moveaxis(
                jnp.fft.rfftn(kernel, axes=axes, norm="ortho"), (1, 2), (-2, -1)
            )

        blocks = spectrum(value)
        rows = blocks.shape[-2]
        if extra is not None:
            blocks = jnp.concatenate((blocks, spectrum(extra)), axis=-2)
        direction = jnp.moveaxis(polar(blocks, *args)[..., :rows, :], (-2, -1), (1, 2))
        if short:
            _, inverse = _small_dft(spatial)
            kernel = (
                jnp.concatenate((direction.real, direction.imag), axis=-1) @ inverse
            )
        else:
            kernel = jnp.fft.irfftn(
                direction, s=spatial, axes=tuple(range(3, direction.ndim)), norm="ortho"
            )
        return layout.ungroup(kernel, value.shape)

    axes = jax.sharding.get_abstract_mesh().explicit_axes
    if axes:
        return jax.sharding.auto_axes(
            shape_direction, axes=axes, out_sharding=jax.typeof(momentum).sharding.spec
        )(momentum, innovation, polar_args)
    return shape_direction(momentum, innovation, polar_args)


def calibrate_kernel(direction, rms, eps):
    return direction * (rms / (jnp.sqrt(jnp.mean(jnp.square(direction))) + eps))
