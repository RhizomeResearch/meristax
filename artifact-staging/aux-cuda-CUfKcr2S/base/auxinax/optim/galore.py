"""GaLore projected AdamW optimizer."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.utils import (
    _has_nonzero_or_scheduled,
    _is_aux_leaf,
    _reject_complex_tree,
    _require_trainable_tree,
    _resolve_scalar,
    _run_if,
    _safe_increment,
)

from ._projected_adam import (
    corrected_step_size,
    decode_moments,
    direction_and_moments,
    init_moments,
    moment_pair_nbytes,
    resolve_storage,
    update_leaves,
    validate_adam,
)
from ._tensor_factors import (
    auto_partition_matrix_update,
    factor_sharding,
    validate_dimension,
)
from .codecs import MomentStorage, StateCodec

Projection = Literal["std", "auto", "left", "right", "two_sided"]
StateOnRefresh = Literal["reuse_coordinates", "reset", "transport"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GaLoreLeafState:
    """Per-leaf projected or fallback Adam state."""

    basis_left: jax.Array
    basis_right: jax.Array
    mu: Any
    nu: Any
    orientation: Literal["left", "right", "full"] = field(metadata={"static": True})
    projected: bool = field(metadata={"static": True})
    shape: tuple[int, ...] = field(metadata={"static": True})


class ScaleByGaLoreState(NamedTuple):
    """State for GaLore projected Adam."""

    count: jax.Array
    leaves: Any


def _validate_galore_projection(
    *,
    update_interval,
    scale,
    projection,
    basis_method,
    basis_dtype,
    state_on_basis_refresh,
    min_matrix_size,
):
    validate_dimension("GaLore update_interval", update_interval)
    validate_dimension("GaLore min_matrix_size", min_matrix_size, minimum=0)
    if not 0.0 < scale < math.inf:
        raise ValueError("GaLore scale must be finite and positive.")
    if projection not in {"std", "auto", "left", "right", "two_sided"}:
        raise ValueError(
            "GaLore projection must be 'std', 'auto', 'left', 'right', or 'two_sided'."
        )
    if basis_method != "svd":
        raise NotImplementedError("GaLore currently supports basis_method='svd'.")
    if state_on_basis_refresh not in {"reuse_coordinates", "reset", "transport"}:
        raise ValueError(
            "GaLore state_on_basis_refresh must be 'reuse_coordinates', "
            "'reset', or 'transport'."
        )

    basis_dtype = jax.dtypes.canonicalize_dtype(basis_dtype)
    if not jnp.issubdtype(basis_dtype, jnp.floating):
        raise ValueError("GaLore basis_dtype must be a real floating dtype.")
    return basis_dtype


def galore_adamw(
    learning_rate: optax.ScalarOrSchedule,
    *,
    rank: int,
    update_interval: int = 200,
    scale: float = 1.0,
    projection: Projection = "std",
    basis_method: Literal["svd", "randomized_svd"] = "svd",
    canonicalize_basis: bool = False,
    basis_dtype: jax.typing.DTypeLike = jnp.float32,
    state_on_basis_refresh: StateOnRefresh = "reuse_coordinates",
    min_matrix_size: int = 4096,
    b1: jax.typing.ArrayLike = 0.9,
    b2: jax.typing.ArrayLike = 0.999,
    eps: jax.typing.ArrayLike = 1e-6,
    eps_root: jax.typing.ArrayLike = 0.0,
    mu_dtype: MomentStorage = jnp.float32,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
) -> optax.GradientTransformation:
    """AdamW with GaLore low-rank moment states for eligible matrices.

    ``weight_decay_mask`` is a tree with the structure of the params, or a
    callable returning one. Boolean scalars select whole leaves, and arrays
    select individual entries. By default every leaf decays.
    """

    validate_adam(b1, b2, eps, eps_root, weight_decay)
    validate_dimension("GaLore rank", rank)
    basis_dtype = _validate_galore_projection(
        update_interval=update_interval,
        scale=scale,
        projection=projection,
        basis_method=basis_method,
        basis_dtype=basis_dtype,
        state_on_basis_refresh=state_on_basis_refresh,
        min_matrix_size=min_matrix_size,
    )
    resolved_mu_storage = resolve_storage(mu_dtype, caller="galore_adamw")
    codec = resolved_mu_storage if isinstance(resolved_mu_storage, StateCodec) else None
    decay_requires_params = _has_nonzero_or_scheduled(weight_decay)

    def init_fn(params):
        _require_trainable_tree(params, caller="galore_adamw")
        _reject_complex_tree(params, "GaLore")
        leaves = jax.tree.map(
            lambda param: _init_leaf_state(
                param,
                rank=rank,
                projection=projection,
                basis_dtype=basis_dtype,
                mu_storage=resolved_mu_storage,
                min_matrix_size=min_matrix_size,
            ),
            params,
            is_leaf=_is_aux_leaf,
        )
        return ScaleByGaLoreState(count=jnp.zeros([], jnp.int32), leaves=leaves)

    @auto_partition_matrix_update
    @jax.default_matmul_precision("highest")
    def update_fn(updates, state, params=None):
        _reject_complex_tree(updates, "GaLore")
        if params is not None:
            _reject_complex_tree(params, "GaLore")
        count_inc = _safe_increment(state.count)
        age = state.count % update_interval
        should_refresh = age == 0
        wd_step = _resolve_scalar(weight_decay, state.count)
        lr = _resolve_scalar(learning_rate, state.count)

        leaves = _refresh_projected_leaves(
            updates,
            state.leaves,
            should_refresh=should_refresh,
            canonicalize_basis=canonicalize_basis,
            transport=state_on_basis_refresh == "transport",
            b2=b2,
            basis_dtype=basis_dtype,
            codec=codec,
        )
        step_size = corrected_step_size(lr, count_inc, b1, b2)
        reset = state_on_basis_refresh == "reset"
        # Only the projected leaves restart Adam at each basis change.
        projected_step_size = (
            corrected_step_size(lr, age + 1, b1, b2) if reset else step_size
        )
        new_updates, new_leaves = update_leaves(
            updates,
            leaves,
            params,
            caller="galore_adamw",
            step=lambda grad, leaf: _update_leaf(
                grad,
                leaf,
                step_size=projected_step_size if leaf.projected else step_size,
                reset=should_refresh if reset and leaf.projected else None,
                b1=b1,
                b2=b2,
                eps=eps,
                eps_root=eps_root,
                scale=scale,
                mu_storage=resolved_mu_storage,
            ),
            learning_rate=lr,
            weight_decay=wd_step,
            weight_decay_mask=weight_decay_mask,
            decay_requires_params=decay_requires_params,
        )
        return new_updates, ScaleByGaLoreState(count=count_inc, leaves=new_leaves)

    return optax.GradientTransformation(init_fn, update_fn)


def projected_state_nbytes(
    shape: tuple[int, ...],
    *,
    rank: int,
    projection: Projection = "std",
    basis_dtype: jax.typing.DTypeLike = jnp.float32,
    moment_dtype: MomentStorage = jnp.float32,
    min_matrix_size: int = 4096,
) -> int:
    """Estimate GaLore basis plus two projected moment buffers for one leaf."""

    validate_dimension("GaLore rank", rank)
    validate_dimension("GaLore min_matrix_size", min_matrix_size, minimum=0)
    if len(shape) != 2 or math.prod(shape) < min_matrix_size:
        return moment_pair_nbytes(shape, moment_dtype, caller="projected_state_nbytes")
    rows, cols = shape
    rank = min(rank, rows, cols)
    orientation = _resolve_orientation(rows, cols, projection)
    basis_items = (
        (rows + cols) * rank
        if orientation == "full"
        else (rows if orientation == "left" else cols) * rank
    )
    coord_shape = (
        (rank, rank)
        if orientation == "full"
        else ((rank, cols) if orientation == "left" else (rows, rank))
    )
    return int(
        basis_items * jax.dtypes.canonicalize_dtype(basis_dtype).itemsize
    ) + moment_pair_nbytes(coord_shape, moment_dtype, caller="projected_state_nbytes")


def _init_leaf_state(
    param: Any,
    *,
    rank: int,
    projection: Projection,
    basis_dtype,
    mu_storage: MomentStorage,
    min_matrix_size: int,
) -> Any:
    if _is_aux_leaf(param):
        return param
    if not _eligible(param, min_matrix_size=min_matrix_size):
        empty = jnp.zeros((0,), dtype=basis_dtype)
        mu, nu = init_moments(param, mu_storage)
        return GaLoreLeafState(
            empty,
            jnp.zeros_like(empty),
            mu,
            nu,
            "full",
            False,
            tuple(param.shape),
        )
    rows, cols = param.shape
    rank = min(rank, rows, cols)
    orientation = _resolve_orientation(rows, cols, projection)
    empty = jnp.zeros((0,), dtype=basis_dtype, device=factor_sharding(param))
    basis_left = (
        empty
        if orientation == "right"
        else jnp.zeros(
            (rows, rank), dtype=basis_dtype, device=factor_sharding(param, 0, None)
        )
    )
    basis_right = (
        empty
        if orientation == "left"
        else jnp.zeros(
            (cols, rank), dtype=basis_dtype, device=factor_sharding(param, 1, None)
        )
    )
    if orientation == "left":
        coord_shape, axes = (rank, cols), (None, 1)
    elif orientation == "right":
        coord_shape, axes = (rows, rank), (0, None)
    else:
        coord_shape, axes = (rank, rank), (None, None)
    subspace_sharding = factor_sharding(param, *axes)
    mu, nu = init_moments(
        param, mu_storage, shape=coord_shape, sharding=subspace_sharding
    )
    return GaLoreLeafState(
        basis_left,
        basis_right,
        mu,
        nu,
        orientation,
        True,
        tuple(param.shape),
    )


def _update_leaf(
    grad: Any,
    state: Any,
    *,
    step_size,
    reset,
    b1,
    b2,
    eps,
    eps_root,
    scale: float,
    mu_storage: MomentStorage,
) -> tuple[jax.Array, GaLoreLeafState]:
    projected = state.projected
    basis_left, basis_right = state.basis_left, state.basis_right
    # Project and square in float32: low-precision matmuls and squares lose
    # the small gradient components the moments accumulate.
    moment_grad = grad.astype(jnp.float32)
    if projected:
        moment_grad = _project(moment_grad, basis_left, basis_right, state.orientation)
    update, mu, nu = direction_and_moments(
        moment_grad, state.mu, state.nu, b1, b2, eps, eps_root, mu_storage, reset=reset
    )
    if projected:
        update = _reconstruct(update, basis_left, basis_right, state.orientation)
        update = update * scale
    return -step_size * update, replace(state, mu=mu, nu=nu)


def _refresh_projected_leaves(
    grads: Any,
    leaves: Any,
    *,
    should_refresh,
    transport: bool,
    b2,
    canonicalize_basis: bool = False,
    basis_dtype,
    codec: StateCodec | None = None,
) -> Any:
    """Refresh every projected basis on refresh steps, transporting moments."""

    flat, treedef = jax.tree.flatten(leaves, is_leaf=_is_state_or_passthrough)
    flat_grads = treedef.flatten_up_to(grads)
    projected = [
        index
        for index, leaf in enumerate(flat)
        if isinstance(leaf, GaLoreLeafState) and leaf.projected
    ]
    if not projected:
        return leaves

    def current(state):
        moments = (state.mu, state.nu) if transport else ()
        return (state.basis_left, state.basis_right, *moments)

    def refresh(_):
        refreshed = []
        for index in projected:
            state = flat[index]
            bases = _fresh_basis(
                flat_grads[index], state, basis_dtype, canonicalize_basis
            )
            moments = (
                _transported_moments(state, *bases, b2=b2, codec=codec)
                if transport
                else ()
            )
            refreshed.append((*bases, *moments))
        return refreshed

    # The SVDs run once per refresh interval. Skip them all in one _run_if:
    # a lax.cond stalls H100 GPUs (driver 595) when XLA captures it into a
    # CUDA graph, and each _run_if is a while loop that splits the update's
    # CUDA graph.
    refreshed = _run_if(
        should_refresh, refresh, [current(flat[index]) for index in projected]
    )
    for index, (basis_left, basis_right, *moments) in zip(
        projected, refreshed, strict=True
    ):
        state = replace(flat[index], basis_left=basis_left, basis_right=basis_right)
        if transport:
            state = replace(state, mu=moments[0], nu=moments[1])
        flat[index] = state
    return jax.tree.unflatten(treedef, flat)


def _fresh_basis(
    grad: jax.Array, state: GaLoreLeafState, basis_dtype, canonicalize_basis
) -> tuple[jax.Array, jax.Array]:
    basis = state.basis_right if state.orientation == "right" else state.basis_left
    basis_left, basis_right = _basis_from_grad(grad, state.orientation, basis.shape[1])
    if canonicalize_basis:
        if state.orientation != "right":
            basis_left = _canonicalize_basis(basis_left)
        if state.orientation != "left":
            basis_right = _canonicalize_basis(basis_right)
    return (
        state.basis_left
        if state.orientation == "right"
        else basis_left.astype(basis_dtype),
        state.basis_right
        if state.orientation == "left"
        else basis_right.astype(basis_dtype),
    )


def _transported_moments(
    state: GaLoreLeafState,
    basis_left: jax.Array,
    basis_right: jax.Array,
    *,
    b2,
    codec: StateCodec | None = None,
) -> tuple[Any, Any]:
    """Express ``state``'s moments in the new bases."""

    mu, nu = decode_moments(state.mu, state.nu, b2, codec=codec)
    # Transform the diagonal second moment under the same change of basis.
    # This drops off-diagonal covariance terms, as in diagonal Adam.
    if state.orientation != "right":
        overlap = basis_left.T.astype(jnp.float32) @ state.basis_left.astype(
            jnp.float32
        )
        mu = overlap @ mu
        nu = jnp.square(overlap) @ nu
    if state.orientation != "left":
        overlap = state.basis_right.T.astype(jnp.float32) @ basis_right.astype(
            jnp.float32
        )
        mu = mu @ overlap
        nu = nu @ jnp.square(overlap)
    if codec is not None:
        return (
            codec.encode_leaf(mu, state.mu, role="mu"),
            codec.encode_leaf(nu, state.nu, role="nu"),
        )
    return mu.astype(state.mu.dtype), nu.astype(state.nu.dtype)


def _basis_from_grad(
    grad: jax.Array,
    orientation: Literal["left", "right", "full"],
    rank: int,
) -> tuple[jax.Array, jax.Array]:
    grad32 = grad.astype(jnp.float32)
    u, _, vh = jnp.linalg.svd(grad32, full_matrices=False)
    if orientation == "left":
        return u[:, :rank], jnp.zeros((0,), dtype=grad32.dtype)
    if orientation == "right":
        return jnp.zeros((0,), dtype=grad32.dtype), vh[:rank].T
    return u[:, :rank], vh[:rank].T


def _canonicalize_basis(basis: jax.Array) -> jax.Array:
    abs_basis = jnp.abs(basis)
    pivot = jnp.argmax(abs_basis, axis=0)
    signs = jnp.sign(jnp.take_along_axis(basis, pivot[None, :], axis=0)[0])
    signs = jnp.where(signs == 0, 1.0, signs)
    return basis * signs[None, :]


def _project(
    grad: jax.Array,
    basis_left: jax.Array,
    basis_right: jax.Array,
    orientation: Literal["left", "right", "full"],
) -> jax.Array:
    if orientation == "left":
        return basis_left.T.astype(grad.dtype) @ grad
    if orientation == "right":
        return grad @ basis_right.astype(grad.dtype)
    return basis_left.T.astype(grad.dtype) @ grad @ basis_right.astype(grad.dtype)


def _reconstruct(
    update: jax.Array,
    basis_left: jax.Array,
    basis_right: jax.Array,
    orientation: Literal["left", "right", "full"],
) -> jax.Array:
    if orientation == "left":
        return basis_left.astype(update.dtype) @ update
    if orientation == "right":
        return update @ basis_right.T.astype(update.dtype)
    return basis_left.astype(update.dtype) @ update @ basis_right.T.astype(update.dtype)


def _eligible(param: Any, *, min_matrix_size: int) -> bool:
    return (
        hasattr(param, "shape")
        and len(param.shape) == 2
        and math.prod(param.shape) >= min_matrix_size
    )


def _resolve_orientation(
    rows: int,
    cols: int,
    projection: Projection,
) -> Literal["left", "right", "full"]:
    if projection == "std":
        return "right" if rows >= cols else "left"
    if projection == "auto":
        return "right" if rows <= cols else "left"
    if projection == "two_sided":
        return "full"
    return projection


def _is_state_or_passthrough(value: Any) -> bool:
    return isinstance(value, GaLoreLeafState) or _is_aux_leaf(value)


__all__ = (
    "GaLoreLeafState",
    "ScaleByGaLoreState",
    "galore_adamw",
    "projected_state_nbytes",
)
