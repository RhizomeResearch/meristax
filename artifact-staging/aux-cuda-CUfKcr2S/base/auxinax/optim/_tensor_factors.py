"""Axis-wise linear algebra for tensor preconditioners."""

import math
from functools import partial, wraps
from numbers import Integral

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec

from auxinax.utils import _is_aux_leaf, _is_rbg_key, _is_single_device_sharding


def validate_dimension(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def normal_sketches(key, shapes):
    """Draw independent FP32 sketches, batching Threefry by projection shape."""
    return normal_sketches_from_keys(jax.random.split(key, len(shapes)), shapes)


def normal_sketches_from_keys(keys, shapes):
    return normal_draws(keys, [(shape, jnp.float32) for shape in shapes])


def normal_draws(keys, requests):
    """Batch Threefry by shape and dtype, reserving keys for excluded leaves.

    RBG vmap consumes only the first key. A mapped loop would materialize
    every full gradient's noise at once, so draw those leaves independently.
    """
    groups = {}
    for i, request in enumerate(requests):
        if request is not None:
            groups.setdefault(request, []).append(i)
    draws = [None] * len(keys)
    for (shape, dtype), indices in groups.items():
        draw = partial(jax.random.normal, shape=shape, dtype=dtype)
        if len(indices) == 1 or _is_rbg_key(keys):
            for i in indices:
                draws[i] = draw(keys[i])
        else:
            batch = jax.vmap(draw)(
                keys if len(indices) == len(keys) else keys[jnp.asarray(indices)]
            )
            for i, sample in zip(indices, batch, strict=True):
                draws[i] = sample
    return draws


def merged_shape(shape, limit):
    dims = []
    size = 1
    for dim in shape:
        if size > 1 and size * dim > limit:
            dims.append(size)
            size = 1
        size *= dim
    if size != 1 or not dims:
        dims.append(size)
    return tuple(dims)


def axis_product(tensor, matrix, axis):
    """Multiply a tensor unfolding on its left and restore its axes."""
    result = jnp.tensordot(matrix, tensor, axes=((1,), (axis,)), precision="highest")
    return jnp.moveaxis(result, 0, axis)


def axis_gram(tensor, axis):
    rows = jnp.moveaxis(tensor, axis, 0).reshape((tensor.shape[axis], -1))
    return jnp.matmul(rows, rows.T, precision="highest")


def gram_inputs(tensor, decay):
    """Return one scaled FP32 tensor, its scale, and the remaining Gram weight."""
    weight = 1.0 - decay if decay < 1.0 else 1.0
    data = tensor.astype(jnp.float32)
    if weight == 1.0 or tensor.dtype == jnp.float16:
        return data, 1.0, weight
    # A raw Gram can overflow before multiplying by its EMA weight.
    # Round the input scale down to a power of two to keep the dot
    # symmetric and avoid an extra rounding of ordinary gradients.
    scale = 2.0 ** ((math.frexp(weight)[1] - 1) // 2)
    return data * scale, scale, weight / scale**2


def update_grams(data, statistics, decay, weight):
    """Accumulate the weighted Gram of each eligible tensor unfolding."""
    return tuple(
        None if gram is None else decay * gram + weight * axis_gram(data, axis)
        for axis, gram in enumerate(statistics)
    )


def flatten_parameters(tree):
    return jax.tree.flatten(tree, is_leaf=_is_aux_leaf)


def _parameter_sharding(param):
    sharding = getattr(param, "sharding", None)
    if sharding is None and jax.sharding.get_abstract_mesh().explicit_axes:
        # Tracers carry explicit partition axes in their type.
        sharding = jax.typeof(param).sharding
    # A parameter created before entering the mesh can trace with an empty
    # abstract mesh. JAX rejects that as a placement constraint.
    if isinstance(sharding, NamedSharding) and sharding.mesh.empty:
        return None
    return sharding


def auto_partition_matrix_update(update):
    """Let XLA partition intermediate matrix operations on explicit mesh axes."""

    @wraps(update)
    def wrapped(updates, state, params=None):
        axes = jax.sharding.get_abstract_mesh().explicit_axes
        if not axes:
            return update(updates, state, params)
        # QR, top-k and blocked reshapes may need different layouts internally.
        # Restore the caller's gradient and persistent state layouts on return.
        outputs = jax.tree.map(lambda x: jax.typeof(x).sharding.spec, (updates, state))
        return jax.sharding.auto_axes(update, axes=axes, out_sharding=outputs)(
            updates, state, params
        )

    return wrapped


def factor_sharding(param, *source_axes):
    """Keep the parameter axes a factor indexes, replicating rank and contracted axes."""
    sharding = _parameter_sharding(param)
    if isinstance(sharding, NamedSharding):
        spec = tuple(
            sharding.spec[i] if i is not None and i < len(sharding.spec) else None
            for i in source_axes
        )
        return NamedSharding(sharding.mesh, PartitionSpec(*spec))
    return sharding if _is_single_device_sharding(sharding) else None


def place_factor(value, param, *source_axes):
    """Place a sampled factor during eager, jitted, or vmapped initialization."""
    sharding = factor_sharding(param, *source_axes)
    if isinstance(sharding, NamedSharding) and isinstance(
        sharding.mesh, jax.sharding.AbstractMesh
    ):
        return jax.sharding.reshard(value, sharding.spec)
    return jax.device_put(value, sharding)


def outer_sharding(left, left_axis, right, right_axis):
    """Place a matrix on its row and column source axes without using a mesh axis twice."""
    rows = _parameter_sharding(left)
    cols = _parameter_sharding(right)
    if not isinstance(rows, NamedSharding):
        return (
            factor_sharding(right, None, right_axis)
            if isinstance(cols, NamedSharding)
            else factor_sharding(left, left_axis, None)
        )
    row = rows.spec[left_axis] if left_axis < len(rows.spec) else None
    column = None
    if isinstance(cols, NamedSharding):
        if cols.mesh != rows.mesh:
            raise ValueError("Adapter factors must share a device mesh.")
        column = cols.spec[right_axis] if right_axis < len(cols.spec) else None
        if row is not None and column is not None:
            row_axes = row if isinstance(row, tuple) else (row,)
            col_axes = column if isinstance(column, tuple) else (column,)
            column = tuple(a for a in col_axes if a not in row_axes) or None
    return NamedSharding(rows.mesh, PartitionSpec(row, column))


def block_sharding(param, block_count):
    """Partition independent blocks across the parameter mesh when the batch divides it."""
    sharding = _parameter_sharding(param)
    if not isinstance(sharding, NamedSharding):
        return factor_sharding(param)
    axes = tuple(
        axis
        for part in sharding.spec
        if part is not None
        for axis in (part if isinstance(part, tuple) else (part,))
    )
    size = 1
    for axis in axes:
        size *= sharding.mesh.shape[axis]
    batch = axes if axes and block_count % size == 0 else None
    return NamedSharding(sharding.mesh, PartitionSpec(batch, None, None))
