"""NorMuon, ContraMuon, and ContraNorMuon matrix optimizers.

NorMuon applies Muon-style Newton-Schulz orthogonalization, then normalizes
rows or columns with a second-moment accumulator in the matrix layout described
by ``MatrixDimensionNumbers``. The default rescaling preserves the Muon update
norm after normalization, matching the reference implementation.
"""

import math
from collections.abc import Callable
from functools import partial
from numbers import Real
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.optim._tensor_factors import auto_partition_matrix_update, factor_sharding
from auxinax.optim.adam import adamw
from auxinax.optim.codecs import MomentStorage, _resolve_moment_storage
from auxinax.optim.convolution import ConvLayout, calibrate_kernel
from auxinax.optim.dimension_numbers import (
    MatrixDimensionNumbers,
    WeightDimNumOrFn,
    _compute_matrix_reshape,
    _get_dimension_numbers,
    _is_dimension_numbers_leaf,
    _make_matrix_partition_fns,
    _resolve_update_dimension_numbers,
    _validate_matrix_operand,
)
from auxinax.optim.muon import (
    MuonDimensionNumbers,
    scale_by_muon_shape,
)
from auxinax.optim.orthogonalization import (
    MUON_NS_COEFFS,
    MuonNsCoeffs,
    MuonPreconditioning,
    orthogonalize_via_newton_schulz,
    resolve_ns_coeffs,
)
from auxinax.utils import (
    MomentumAccumulator,
    _add_decayed_weights,
    _fresh_prng_key,
    _has_nonzero_or_scheduled,
    _init_first_moment_tree,
    _is_aux_leaf,
    _max_component,
    _momentum_grad_scale,
    _norm_prescale,
    _prepare_first_moment_runtime,
    _require_trainable_tree,
    _sqrt_norm,
    _unzip_leaf_tuple_tree,
    _validate_beta_static_scalar,
    _validate_positive_static_scalar,
)

NorMuonNormalizationAxis = Literal["row", "reduction", "column", "output", "auto"]
NorMuonRescale = Literal["preserve_update_norm", "fixed_rms", "none", "track3"]


class ScaleByNorMuonState(NamedTuple):
    """State for Muon variants with optional NorMuon second moment.

    ``nu`` is ``None`` when ``beta2=None``: plain Muon and ContraMuon keep no
    second moment.
    """

    count: jax.Array
    mu: optax.Updates
    nu: optax.Updates | None
    key: jax.Array | None


def _zeros_for_nu(
    param: Any,
    dim_nums: MatrixDimensionNumbers | ConvLayout | None,
    dtype: jax.typing.DTypeLike,
    normalization_axis: NorMuonNormalizationAxis,
) -> Any:
    if _is_aux_leaf(param) or dim_nums is None:
        return param
    reshape_fn, _ = _compute_matrix_reshape(param, dim_nums)
    matrix = reshape_fn(param)
    axis = _normalize_axis_for_nor(matrix, normalization_axis)
    if isinstance(dim_nums, ConvLayout) and dim_nums.mode == "fourier":
        axis = -1
    if axis == -1:
        shape = (*matrix.shape[:-1], 1)
    else:
        shape = (*matrix.shape[:-2], 1, matrix.shape[-1])
    return jnp.zeros(
        shape,
        dtype=dtype,
        device=factor_sharding(
            matrix, 0, 1 if axis == -1 else None, None if axis == -1 else 2
        ),
    )


def _orthogonalize_muon(
    x: jax.Array,
    ns_iters: int,
    eps: jax.typing.ArrayLike,
    ns_coeffs: jax.Array,
    preconditioning: MuonPreconditioning,
) -> jax.Array:
    return orthogonalize_via_newton_schulz(
        x,
        jnp.asarray(ns_coeffs),
        ns_steps=ns_iters,
        preconditioning=preconditioning,
        eps=eps,
        dimension_numbers=MuonDimensionNumbers(reduction_axis=-2, output_axis=-1),
    )


def _operator_normalize_power_iter(
    x: jax.Array,
    eps: jax.typing.ArrayLike,
    power_iters: int,
) -> jax.Array:
    x = x.astype(jnp.float32)
    scale = _norm_prescale(_max_component(x, axis=(-2, -1), keepdims=True))
    x = x * scale
    eps32 = jnp.asarray(eps, dtype=jnp.float32) * scale
    col_norms = jnp.sum(jnp.square(x), axis=-2)
    col_idx = jnp.argmax(col_norms, axis=-1)
    v = jax.nn.one_hot(col_idx, x.shape[-1], dtype=x.dtype)[..., None]

    def body_fn(_, v_):
        u = x @ v_
        u = u / jnp.maximum(jnp.linalg.norm(u, axis=(-2, -1), keepdims=True), eps32)
        v_next = jnp.swapaxes(x, -1, -2) @ u
        return v_next / jnp.maximum(
            jnp.linalg.norm(v_next, axis=(-2, -1), keepdims=True), eps32
        )

    v = jax.lax.fori_loop(0, power_iters, body_fn, v, unroll=True)
    op_norm = jnp.maximum(jnp.linalg.norm(x @ v, axis=(-2, -1), keepdims=True), eps32)
    return x / op_norm


def _normalize_axis_for_nor(
    update: jax.Array,
    normalization_axis: NorMuonNormalizationAxis,
) -> int:
    if normalization_axis in ("row", "reduction"):
        return -1
    if normalization_axis in ("column", "output"):
        return -2
    if normalization_axis != "auto":
        raise ValueError(
            "normalization_axis must be one of 'row', 'reduction', 'column', "
            f"'output', or 'auto', got {normalization_axis!r}."
        )
    if update.shape[-2] >= update.shape[-1]:
        return -1
    return -2


def _normuon_leaf_update(
    direction: Any,
    dim_nums: MatrixDimensionNumbers | ConvLayout | None,
    nu: Any,
    *,
    beta2: jax.typing.ArrayLike | None,
    eps: jax.typing.ArrayLike,
    ns_iters: int,
    ns_coeffs: jax.Array,
    preconditioning: MuonPreconditioning,
    contra_coeff: jax.typing.ArrayLike,
    contra_enabled: bool,
    contra_power_iters: int,
    normalization_axis: NorMuonNormalizationAxis,
    normalization_rescale: NorMuonRescale,
    normalization_rms: jax.typing.ArrayLike,
) -> tuple[Any, Any]:
    if _is_aux_leaf(direction) or dim_nums is None:
        return direction, nu
    _validate_matrix_operand(direction, dim_nums, "scale_by_normuon")
    if direction.ndim < 2:
        raise ValueError(
            f"Muon-variant optimized parameters must have rank >= 2, got {direction.ndim=}."
        )

    def update_variance(values, axis, beta):
        weight = _momentum_grad_scale(beta, "ema")
        mean_square = jnp.mean(jnp.square(values), axis=axis, keepdims=True)
        return jnp.float32(beta) * nu.astype(jnp.float32) + weight * mean_square

    reshape_fn, inverse_fn = _compute_matrix_reshape(direction, dim_nums)
    eps32 = jnp.asarray(eps, dtype=jnp.float32)
    if isinstance(dim_nums, ConvLayout) and dim_nums.mode == "fourier":
        if (
            contra_enabled
            or normalization_axis not in ("row", "reduction")
            or normalization_rescale != "preserve_update_norm"
        ):
            raise ValueError(
                "Fourier NorMuon uses per-output normalization and ConvLayout.target_rms; use flatten for other normalization or ContraMuon."
            )
        ortho = orthogonalize_via_newton_schulz(
            direction, ns_coeffs, ns_iters, preconditioning, eps32, dim_nums
        )
        if beta2 is None:
            return calibrate_kernel(ortho, dim_nums.target_rms, eps32), nu
        rows = reshape_fn(ortho)
        nu_new = update_variance(rows, -1, beta2)
        adapted = inverse_fn(rows / (_sqrt_norm(nu_new) + eps32))
        return calibrate_kernel(adapted, dim_nums.target_rms, eps32), nu_new

    matrix = reshape_fn(direction).astype(jnp.float32)
    track3 = normalization_rescale == "track3"
    muon_update = _orthogonalize_muon(
        matrix,
        ns_iters,
        1e-7 if track3 else eps32,
        ns_coeffs,
        preconditioning,
    )

    contra32 = jnp.asarray(contra_coeff, dtype=jnp.float32)
    if contra_enabled:
        normalized_momentum = _operator_normalize_power_iter(
            matrix, eps32, contra_power_iters
        )
        original_norm = jnp.linalg.norm(muon_update, axis=(-2, -1), keepdims=True)
        muon_update = muon_update - 0.5 * contra32 * normalized_momentum
        new_norm = jnp.linalg.norm(muon_update, axis=(-2, -1), keepdims=True)
        muon_update = muon_update * (original_norm / jnp.maximum(new_norm, eps32))

    if track3:
        rows, cols = muon_update.shape[-2:]
        muon_update = muon_update * math.sqrt(max(1, rows / cols))

    if beta2 is None:
        return inverse_fn(muon_update).astype(direction.dtype), nu

    axis = _normalize_axis_for_nor(muon_update, normalization_axis)
    nu_new = update_variance(muon_update, axis, beta2)
    if track3:
        adapted = muon_update * jax.lax.rsqrt(jnp.maximum(nu_new, eps32))
        return inverse_fn(adapted).astype(direction.dtype), nu_new
    adapted = muon_update / (_sqrt_norm(nu_new) + eps32)
    if normalization_rescale == "preserve_update_norm":
        pre_norm = jnp.linalg.norm(muon_update, axis=(-2, -1), keepdims=True)
        post_norm = jnp.linalg.norm(adapted, axis=(-2, -1), keepdims=True)
        adapted = adapted * (pre_norm / (post_norm + eps32))
    elif normalization_rescale == "fixed_rms":
        rms = jnp.sqrt(jnp.mean(jnp.square(adapted), axis=(-2, -1), keepdims=True))
        adapted = adapted * (
            jnp.asarray(normalization_rms, dtype=jnp.float32) / (rms + eps32)
        )
    elif normalization_rescale != "none":
        raise ValueError(
            "normalization_rescale must be 'preserve_update_norm', "
            f"'fixed_rms', 'none', or 'track3', got {normalization_rescale!r}."
        )
    return inverse_fn(adapted).astype(direction.dtype), nu_new


def scale_by_normuon(
    beta1: jax.typing.ArrayLike = 0.95,
    beta2: jax.typing.ArrayLike | None = 0.95,
    eps: jax.typing.ArrayLike = 1e-8,
    ns_iters: int = 5,
    ns_coeffs: MuonNsCoeffs = MUON_NS_COEFFS,
    *,
    contra_coeff: jax.typing.ArrayLike = 0.0,
    contra_power_iters: int = 5,
    normalization_axis: NorMuonNormalizationAxis = "row",
    normalization_rescale: NorMuonRescale = "preserve_update_norm",
    normalization_rms: jax.typing.ArrayLike = 0.2,
    preconditioning: MuonPreconditioning = "frobenius",
    momentum_accumulator: MomentumAccumulator = "ema",
    mu_dtype: MomentStorage = None,
    nesterov: bool = True,
    bias_correction: bool = False,
    weight_dimension_numbers: WeightDimNumOrFn | None = None,
    key: jax.Array | None = None,
) -> optax.GradientTransformation:
    """Scale updates with NorMuon/ContraMuon matrix directions.

    ``beta2=None`` disables NorMuon's second-moment normalization, giving plain
    Muon when ``contra_coeff=0`` and ContraMuon when ``contra_coeff>0``.
    ``normalization_axis`` is interpreted after reshaping with
    ``MatrixDimensionNumbers`` into ``(..., reduction, output)``. The default
    ``"row"`` matches the reference NorMuon implementation by averaging across
    output columns. ``normalization_rescale="preserve_update_norm"`` preserves
    the pre-normalization Muon update norm. NorMuon adds ``eps`` to the RMS after
    taking the square root. ``"fixed_rms"`` scales to
    ``normalization_rms`` RMS. The Track 3 rule uses a 1e-7 polar norm offset,
    scales by sqrt(max(1, rows/cols)) before updating the variance, and clamps
    the variance to ``eps`` before taking its inverse square root.
    """
    if ns_iters < 1:
        raise ValueError(f"ns_iters must be >= 1, got {ns_iters}")
    if contra_power_iters < 1:
        raise ValueError(f"contra_power_iters must be >= 1, got {contra_power_iters}")
    _validate_beta_static_scalar("beta1", beta1)
    if beta2 is not None:
        _validate_beta_static_scalar("beta2", beta2)
    _validate_positive_static_scalar("eps", eps)
    if normalization_rescale == "fixed_rms":
        _validate_positive_static_scalar("normalization_rms", normalization_rms)

    resolved_mu_storage = _resolve_moment_storage(
        mu_dtype,
        allow_ema_codec=(momentum_accumulator == "ema"),
        allow_split_codec=True,
        caller="scale_by_normuon",
    )

    contra_enabled = not isinstance(contra_coeff, Real) or bool(contra_coeff != 0.0)

    def resolve_dim_nums(params_or_updates):
        return _get_dimension_numbers(weight_dimension_numbers, params_or_updates)

    def init_fn(params):
        _require_trainable_tree(params, caller="scale_by_normuon")
        state_key = _fresh_prng_key(key)
        dim_nums = resolve_dim_nums(params)
        return ScaleByNorMuonState(
            count=jnp.zeros([], jnp.int32),
            mu=_init_first_moment_tree(params, resolved_mu_storage),
            nu=None
            if beta2 is None
            else jax.tree.map(
                lambda p, d: _zeros_for_nu(p, d, jnp.float32, normalization_axis),
                params,
                dim_nums,
                is_leaf=_is_dimension_numbers_leaf,
            ),
            key=state_key,
        )

    @auto_partition_matrix_update
    def update_fn(updates, state, params=None):
        dim_nums = _resolve_update_dimension_numbers(
            weight_dimension_numbers,
            params=params,
            updates=updates,
            transform_name="scale_by_normuon",
        )
        jax.tree.map(
            lambda u, d: _validate_matrix_operand(u, d, "scale_by_normuon"),
            updates,
            dim_nums,
            is_leaf=_is_dimension_numbers_leaf,
        )
        runtime = _prepare_first_moment_runtime(
            updates,
            state.mu,
            state.count,
            state.key,
            beta1,
            resolved_mu_storage,
            nesterov=nesterov,
            bias_correction=bias_correction,
            momentum_accumulator=momentum_accumulator,
            keep_mu_f32=False,
        )
        count_inc = runtime.count
        direction = runtime.direction

        resolved_ns_coeffs = resolve_ns_coeffs(ns_coeffs, ns_iters)
        leaf_update = partial(
            _normuon_leaf_update,
            beta2=beta2,
            eps=eps,
            ns_iters=ns_iters,
            ns_coeffs=resolved_ns_coeffs,
            preconditioning=preconditioning,
            contra_coeff=contra_coeff,
            contra_enabled=contra_enabled,
            contra_power_iters=contra_power_iters,
            normalization_axis=normalization_axis,
            normalization_rescale=normalization_rescale,
            normalization_rms=normalization_rms,
        )
        if state.nu is None:
            new_updates = jax.tree.map(
                lambda u, d: leaf_update(u, d, None)[0],
                direction,
                dim_nums,
                is_leaf=_is_dimension_numbers_leaf,
            )
            nu = None
        else:
            result = jax.tree.map(
                leaf_update,
                direction,
                dim_nums,
                state.nu,
                is_leaf=_is_dimension_numbers_leaf,
            )
            new_updates, nu = _unzip_leaf_tuple_tree(
                result, 2, like=direction, is_leaf=_is_dimension_numbers_leaf
            )

        return new_updates, ScaleByNorMuonState(
            count=count_inc,
            mu=runtime.mu_stored,
            nu=nu,
            key=runtime.key,
        )

    return optax.GradientTransformation(init_fn, update_fn)


def scale_by_normuon_shape(
    weight_dimension_numbers: WeightDimNumOrFn | None = None,
    consistent_rms: jax.typing.ArrayLike | None = None,
) -> optax.GradientTransformation:
    """Scale Muon-variant matrix directions using Muon-style shape factors."""
    return scale_by_muon_shape(
        weight_dimension_numbers=weight_dimension_numbers,
        consistent_rms=consistent_rms,
    )


def _partitioned_muon_variant(
    *,
    label: str,
    learning_rate: optax.ScalarOrSchedule,
    beta1: jax.typing.ArrayLike,
    beta2: jax.typing.ArrayLike | None,
    eps: jax.typing.ArrayLike,
    weight_decay: optax.ScalarOrSchedule,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None,
    ns_iters: int,
    ns_coeffs: MuonNsCoeffs,
    contra_coeff: jax.typing.ArrayLike,
    contra_power_iters: int,
    normalization_axis: NorMuonNormalizationAxis,
    normalization_rescale: NorMuonRescale,
    normalization_rms: jax.typing.ArrayLike,
    preconditioning: MuonPreconditioning,
    momentum_accumulator: MomentumAccumulator,
    mu_dtype: MomentStorage,
    nesterov: bool,
    bias_correction: bool,
    adam_nesterov: bool | None = None,
    adam_b1: jax.typing.ArrayLike,
    adam_b2: jax.typing.ArrayLike,
    adam_eps: jax.typing.ArrayLike | None = None,
    adam_eps_root: jax.typing.ArrayLike,
    adam_weight_decay: optax.ScalarOrSchedule | None,
    adam_learning_rate: optax.ScalarOrSchedule | None,
    weight_dimension_numbers: WeightDimNumOrFn | None,
    consistent_rms: jax.typing.ArrayLike | None,
    key: jax.Array | None,
) -> optax.GradientTransformation:
    if adam_learning_rate is None:
        adam_learning_rate = learning_rate
    effective_adam_weight_decay = (
        weight_decay if adam_weight_decay is None else adam_weight_decay
    )

    key_muon, key_adam = jax.random.split(_fresh_prng_key(key), 2)

    partition = _make_matrix_partition_fns(weight_dimension_numbers, label)
    matrix_components = [
        scale_by_normuon(
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            ns_iters=ns_iters,
            ns_coeffs=ns_coeffs,
            contra_coeff=contra_coeff,
            contra_power_iters=contra_power_iters,
            normalization_axis=normalization_axis,
            normalization_rescale=normalization_rescale,
            normalization_rms=normalization_rms,
            preconditioning=preconditioning,
            momentum_accumulator=momentum_accumulator,
            mu_dtype=mu_dtype,
            nesterov=nesterov,
            bias_correction=bias_correction,
            weight_dimension_numbers=partition.masked_specs,
            key=key_muon,
        ),
        scale_by_normuon_shape(
            weight_dimension_numbers=partition.masked_specs,
            consistent_rms=consistent_rms,
        ),
    ]
    if _has_nonzero_or_scheduled(weight_decay):
        matrix_components.append(_add_decayed_weights(weight_decay, weight_decay_mask))
    matrix_components.append(optax.scale_by_learning_rate(learning_rate))

    return optax.partition(
        transforms={
            label: optax.chain(*matrix_components),
            "adam": adamw(
                learning_rate=adam_learning_rate,
                b1=adam_b1,
                b2=adam_b2,
                eps=eps if adam_eps is None else adam_eps,
                eps_root=adam_eps_root,
                weight_decay=effective_adam_weight_decay,
                weight_decay_mask=weight_decay_mask,
                mu_dtype=mu_dtype,
                nesterov=nesterov if adam_nesterov is None else adam_nesterov,
                key=key_adam,
            ),
        },
        param_labels=partition.labels,
    )


def normuon(
    learning_rate: optax.ScalarOrSchedule,
    beta1: jax.typing.ArrayLike = 0.95,
    beta2: jax.typing.ArrayLike = 0.95,
    eps: jax.typing.ArrayLike = 1e-8,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    ns_iters: int = 5,
    ns_coeffs: MuonNsCoeffs = MUON_NS_COEFFS,
    *,
    mu_dtype: MomentStorage = None,
    normalization_axis: NorMuonNormalizationAxis = "row",
    normalization_rescale: NorMuonRescale = "preserve_update_norm",
    normalization_rms: jax.typing.ArrayLike = 0.2,
    preconditioning: MuonPreconditioning = "frobenius",
    momentum_accumulator: MomentumAccumulator = "ema",
    nesterov: bool = True,
    bias_correction: bool = False,
    adam_b1: jax.typing.ArrayLike = 0.9,
    adam_b2: jax.typing.ArrayLike = 0.999,
    adam_eps: jax.typing.ArrayLike | None = None,
    adam_eps_root: jax.typing.ArrayLike = 0.0,
    adam_weight_decay: optax.ScalarOrSchedule | None = None,
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    normuon_weight_dimension_numbers: WeightDimNumOrFn | None = None,
    consistent_rms: jax.typing.ArrayLike | None = None,
    key: jax.Array | None = None,
    adam_nesterov: bool | None = None,
) -> optax.GradientTransformation:
    """NorMuon optimizer with automatic matrix/AdamW partitioning.

    This tracks one second moment along the configured matrix layout after
    reshaping tensors into ``(..., reduction, output)``. The default ``"row"``
    follows the reference NorMuon implementation by averaging over output
    columns and keeping one statistic per reduction row; set ``"auto"`` to use
    rows for tall matrices and columns for wide matrices.
    """
    return _partitioned_muon_variant(
        label="normuon",
        learning_rate=learning_rate,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        ns_iters=ns_iters,
        ns_coeffs=ns_coeffs,
        contra_coeff=0.0,
        contra_power_iters=5,
        normalization_axis=normalization_axis,
        normalization_rescale=normalization_rescale,
        normalization_rms=normalization_rms,
        preconditioning=preconditioning,
        momentum_accumulator=momentum_accumulator,
        mu_dtype=mu_dtype,
        nesterov=nesterov,
        bias_correction=bias_correction,
        adam_nesterov=adam_nesterov,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
        adam_eps=adam_eps,
        adam_eps_root=adam_eps_root,
        adam_weight_decay=adam_weight_decay,
        adam_learning_rate=adam_learning_rate,
        weight_dimension_numbers=normuon_weight_dimension_numbers,
        consistent_rms=consistent_rms,
        key=key,
    )


def contramuon(
    learning_rate: optax.ScalarOrSchedule,
    beta1: jax.typing.ArrayLike = 0.95,
    eps: jax.typing.ArrayLike = 1e-8,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    ns_iters: int = 5,
    ns_coeffs: MuonNsCoeffs = MUON_NS_COEFFS,
    *,
    contra_coeff: jax.typing.ArrayLike = 0.4,
    contra_power_iters: int = 5,
    mu_dtype: MomentStorage = None,
    preconditioning: MuonPreconditioning = "frobenius",
    momentum_accumulator: MomentumAccumulator = "ema",
    nesterov: bool = True,
    bias_correction: bool = False,
    adam_b1: jax.typing.ArrayLike = 0.9,
    adam_b2: jax.typing.ArrayLike = 0.999,
    adam_eps: jax.typing.ArrayLike | None = None,
    adam_eps_root: jax.typing.ArrayLike = 0.0,
    adam_weight_decay: optax.ScalarOrSchedule | None = None,
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    contramuon_weight_dimension_numbers: WeightDimNumOrFn | None = None,
    consistent_rms: jax.typing.ArrayLike | None = None,
    key: jax.Array | None = None,
    adam_nesterov: bool | None = None,
) -> optax.GradientTransformation:
    """ContraMuon optimizer with automatic matrix/AdamW partitioning.

    Subtracts ``contra_coeff / 2`` times a power-iteration estimate of the
    operator-normalized momentum direction, then restores the Muon update norm.
    """
    return _partitioned_muon_variant(
        label="contramuon",
        learning_rate=learning_rate,
        beta1=beta1,
        beta2=None,
        eps=eps,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        ns_iters=ns_iters,
        ns_coeffs=ns_coeffs,
        contra_coeff=contra_coeff,
        contra_power_iters=contra_power_iters,
        normalization_axis="row",
        normalization_rescale="preserve_update_norm",
        normalization_rms=0.2,
        preconditioning=preconditioning,
        momentum_accumulator=momentum_accumulator,
        mu_dtype=mu_dtype,
        nesterov=nesterov,
        bias_correction=bias_correction,
        adam_nesterov=adam_nesterov,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
        adam_eps=adam_eps,
        adam_eps_root=adam_eps_root,
        adam_weight_decay=adam_weight_decay,
        adam_learning_rate=adam_learning_rate,
        weight_dimension_numbers=contramuon_weight_dimension_numbers,
        consistent_rms=consistent_rms,
        key=key,
    )


def contranormuon(
    learning_rate: optax.ScalarOrSchedule,
    beta1: jax.typing.ArrayLike = 0.95,
    beta2: jax.typing.ArrayLike = 0.95,
    eps: jax.typing.ArrayLike = 1e-8,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    ns_iters: int = 5,
    ns_coeffs: MuonNsCoeffs = MUON_NS_COEFFS,
    *,
    contra_coeff: jax.typing.ArrayLike = 0.4,
    contra_power_iters: int = 5,
    mu_dtype: MomentStorage = None,
    normalization_axis: NorMuonNormalizationAxis = "row",
    normalization_rescale: NorMuonRescale = "preserve_update_norm",
    normalization_rms: jax.typing.ArrayLike = 0.2,
    preconditioning: MuonPreconditioning = "frobenius",
    momentum_accumulator: MomentumAccumulator = "ema",
    nesterov: bool = True,
    bias_correction: bool = False,
    adam_b1: jax.typing.ArrayLike = 0.9,
    adam_b2: jax.typing.ArrayLike = 0.999,
    adam_eps: jax.typing.ArrayLike | None = None,
    adam_eps_root: jax.typing.ArrayLike = 0.0,
    adam_weight_decay: optax.ScalarOrSchedule | None = None,
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    contranormuon_weight_dimension_numbers: WeightDimNumOrFn | None = None,
    consistent_rms: jax.typing.ArrayLike | None = None,
    key: jax.Array | None = None,
    adam_nesterov: bool | None = None,
) -> optax.GradientTransformation:
    """ContraMuon plus NorMuon normalization with AdamW fallback."""
    return _partitioned_muon_variant(
        label="contranormuon",
        learning_rate=learning_rate,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        ns_iters=ns_iters,
        ns_coeffs=ns_coeffs,
        contra_coeff=contra_coeff,
        contra_power_iters=contra_power_iters,
        normalization_axis=normalization_axis,
        normalization_rescale=normalization_rescale,
        normalization_rms=normalization_rms,
        preconditioning=preconditioning,
        momentum_accumulator=momentum_accumulator,
        mu_dtype=mu_dtype,
        nesterov=nesterov,
        bias_correction=bias_correction,
        adam_nesterov=adam_nesterov,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
        adam_eps=adam_eps,
        adam_eps_root=adam_eps_root,
        adam_weight_decay=adam_weight_decay,
        adam_learning_rate=adam_learning_rate,
        weight_dimension_numbers=contranormuon_weight_dimension_numbers,
        consistent_rms=consistent_rms,
        key=key,
    )


__all__ = [
    "NorMuonNormalizationAxis",
    "NorMuonRescale",
    "ScaleByNorMuonState",
    "contramuon",
    "contranormuon",
    "normuon",
    "scale_by_normuon",
    "scale_by_normuon_shape",
]
