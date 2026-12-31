"""Hyperball terminal transforms and optimizer wrappers.

Hyperball is a weight-decay alternative that constrains selected parameters to
remain on the L2 sphere defined by their initialization norm.  Given a positive,
unscaled optimizer direction ``u_t`` and logical matrix ``theta_t``, the selected matrix
update is

    d_t       = normalize(u_t + lambda * theta_t)
    theta'   = theta_t - lr * ||theta_0||_2 * d_t
    theta_{t+1} = ||theta_0||_2 * theta' / ||theta'||_2

An exactly zero trial point retains the previous weights,
and the Optax update returned by this transform is ``theta_{t+1} - theta_t``.
The transform is therefore terminal: do not append ``scale_by_learning_rate``
after it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax

import auxinax.optim.muon as optax_muon
from auxinax.optim._matrix_runtime import _with_global_clip
from auxinax.optim.adam import scale_by_adam
from auxinax.optim.aurora import (
    AuroraPolarSteps,
    AuroraWeightDimNumOrFn,
    _build_unscaled_aurora_branch,
)
from auxinax.optim.codecs import MomentStorage
from auxinax.optim.dimension_numbers import (
    WeightDimNumOrFn,
    _get_dimension_numbers,
    _make_dimension_numbers_mask,
    _make_matrix_partition_fns,
    _map_default_matrix_leaf,
    _normalize_axes,
)
from auxinax.optim.normuon import scale_by_normuon
from auxinax.optim.orthogonalization import MUON_NS_COEFFS, MuonPreconditioning
from auxinax.optim.prism import (
    _build_unscaled_prism_branch,
)
from auxinax.optim.psgd import (
    _DEFAULT_KRON_SCHEDULE,
    GradClipMode,
    PreconditionerMode,
    _with_kron_clip,
    scale_by_kron,
)
from auxinax.optim.rmnp import _build_unscaled_rmnp_branch
from auxinax.utils import (
    AxisName,
    MomentumAccumulator,
    _fresh_prng_key,
    _has_nonzero_or_scheduled,
    _is_aux_leaf,
    _reject_complex_tree,
    _require_trainable_tree,
    _resolve_mask,
    _resolve_scalar,
    _safe_increment,
    _scaled_array_l2_norm,
    _validate_nonnegative_static_scalar,
    _validate_positive_static_scalar,
    dist_reduce,
)

from .cautious import _cautious_mask
from .convolution import ConvLayout

MaskOrFn = Any | Callable[[optax.Params], Any] | None


class HyperballState(NamedTuple):
    """State for the terminal Hyperball transform."""

    count: jax.Array
    init_norm: optax.Params


def _is_array_like(x: Any) -> bool:
    return hasattr(x, "shape") and hasattr(x, "dtype")


def _sphere_axes(param, layout):
    if isinstance(layout, ConvLayout):
        # The grouped representation is (group, output, input, *spatial).
        return tuple(range(1, param.ndim + 1))
    if layout is None:
        return None
    reduction, output = _normalize_axes(param, layout)
    axes = reduction + output
    return None if len(axes) == param.ndim else axes


def _sphere_norm(x, axes, axis_name):
    return _scaled_array_l2_norm(
        x, axes, keepdims=axes is not None, axis_name=axis_name
    )


def _initial_radius(param, layout, selected, axis_name):
    if _is_aux_leaf(param):
        return param
    if getattr(selected, "ndim", 0) != 0:
        raise ValueError("hyperball_mask must select entire leaves")
    if selected is False or _is_aux_leaf(selected):
        return optax.MaskedNode()
    axes = _sphere_axes(param, layout)
    grouped = layout.group(param) if isinstance(layout, ConvLayout) else param
    norm, scale = _sphere_norm(grouped, axes, axis_name)
    return norm / scale


def validate_hyperball_radii(state: optax.OptState) -> None:
    """Check allocated radii once on the host after eager or compiled initialization.

    Accepts the state of a complete optimizer, including partitions and chains.
    Reports the parameter path for zero, underflowed or nonfinite logical radii.
    Use Python boolean masks for static exclusions that should allocate no radius.
    """
    paths = {}
    for path, substate in jax.tree.leaves_with_path(
        state, is_leaf=lambda x: isinstance(x, HyperballState)
    ):
        if isinstance(substate, HyperballState):
            for leaf_path, radius in jax.tree.leaves_with_path(substate.init_norm):
                name = jax.tree_util.keystr(path + leaf_path) or "<root>"
                paths[name] = jnp.all(jnp.isfinite(radius) & (radius > 0))
    invalid = [name for name, valid in jax.device_get(paths).items() if not valid]
    if invalid:
        raise ValueError(
            f"Hyperball requires positive finite initial radii at {', '.join(invalid)}. "
            "Route zero-initialized weights to the auxiliary optimizer."
        )


def _all_true_mask(params: optax.Params) -> optax.Params:
    return jax.tree.map(
        lambda p: not _is_aux_leaf(p),
        params,
        is_leaf=_is_aux_leaf,
    )


def _default_rank2_hyperball_mask(params: optax.Params) -> optax.Params:
    """Default HeavyBall-style routing: Hyperball for rank >= 2 leaves."""
    return _map_default_matrix_leaf(
        params,
        lambda p: bool(p.ndim >= 2),
        excluded_value=False,
    )


def _mask_leaf_value(mask_leaf: Any) -> jax.Array:
    if _is_aux_leaf(mask_leaf):
        return jnp.asarray(False, dtype=jnp.bool_)
    return jnp.asarray(mask_leaf, dtype=jnp.bool_)


def _add_decay_to_direction(
    direction: jax.Array,
    param: jax.Array,
    weight_decay: jax.typing.ArrayLike,
    apply_decay: jax.Array,
    *,
    cautious_weight_decay: bool,
) -> jax.Array:
    d32 = direction.astype(jnp.float32)
    # XLA cannot fold `0.0 * param` away, so skip a static zero explicitly.
    if not _has_nonzero_or_scheduled(cast(optax.ScalarOrSchedule, weight_decay)):
        return d32
    p32 = param.astype(jnp.float32)
    wd32 = jnp.asarray(weight_decay, dtype=jnp.float32)

    if cautious_weight_decay:
        same_sign = jnp.logical_not(jnp.signbit(p32) ^ jnp.signbit(d32))
        decay_term = p32 * wd32 * same_sign.astype(jnp.float32)
    else:
        decay_term = p32 * wd32

    return jnp.where(apply_decay, d32 + decay_term, d32)


def _hyperball_leaf_update(
    update: Any,
    param: Any,
    init_norm: Any,
    raw_grad: Any,
    layout: Any,
    hyperball_leaf: Any,
    decay_leaf: Any,
    *,
    learning_rate: jax.typing.ArrayLike,
    fallback_learning_rate: jax.typing.ArrayLike,
    weight_decay: jax.typing.ArrayLike,
    caution: bool,
    cautious_weight_decay: bool,
    fallback_weight_decay: bool,
    eps: float,
    axis_name: AxisName | None,
) -> Any:
    if _is_aux_leaf(update) or _is_aux_leaf(param):
        return update

    u = update.astype(jnp.float32)
    p = param.astype(jnp.float32)
    decay_on = _mask_leaf_value(decay_leaf)

    def with_decay(direction):
        return _add_decay_to_direction(
            direction,
            param,
            weight_decay,
            decay_on,
            cautious_weight_decay=cautious_weight_decay,
        )

    def fallback():
        return -jnp.asarray(fallback_learning_rate, jnp.float32) * (
            with_decay(u) if fallback_weight_decay else u
        )

    if hyperball_leaf is False or _is_aux_leaf(init_norm):
        return fallback()

    direction = with_decay(u)
    axes = _sphere_axes(param, layout)
    grouped = isinstance(layout, ConvLayout)
    if grouped:
        direction, p = layout.group(direction), layout.group(p)
    norm_floor = jnp.float32(eps)
    if caution:
        grad = update if _is_aux_leaf(raw_grad) else raw_grad
        if grouped:
            grad = layout.group(grad)
        direction, accepted, size = _cautious_mask(grad, direction, axes)
        accepted, size = dist_reduce(jnp.stack((accepted, size)), axis_name, "sum")
        # A positive cautious rescaling cancels in normalization, except at the eps floor.
        norm_floor = norm_floor * jnp.maximum(accepted, 1) / jnp.maximum(size, 1)
    norm, scale = _sphere_norm(direction, axes, axis_name)
    unit = (direction * scale) / jnp.maximum(norm, norm_floor * scale)
    step = -jnp.asarray(learning_rate, jnp.float32) * init_norm * unit
    candidate = p + step
    length, scale = _sphere_norm(candidate, axes, axis_name)
    # The origin has no radial projection. The previous point is feasible.
    projected = (candidate * scale) / jnp.where(length == 0, 1.0, length) * init_norm
    # Returning the original step on the sphere also preserves exact no-ops on GPU.
    delta = jnp.where(length == init_norm * scale, step, projected - p)
    delta = jnp.where(length == 0, 0.0, delta)
    if grouped:
        delta = layout.ungroup(delta, param.shape)
    if hyperball_leaf is True:
        return delta
    return jnp.where(hyperball_leaf, delta, fallback())


def apply_hyperball(
    learning_rate: optax.ScalarOrSchedule,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: MaskOrFn = None,
    *,
    hyperball_mask: MaskOrFn = None,
    weight_dimension_numbers: WeightDimNumOrFn | None = None,
    fallback_learning_rate: optax.ScalarOrSchedule | None = None,
    fallback_weight_decay: bool = False,
    caution: bool = False,
    cautious_weight_decay: bool = False,
    eps: float = 1e-12,
    axis_name: AxisName | None = None,
) -> optax.GradientTransformationExtraArgs:
    """Terminal Optax transform implementing Hyperball projection.

    This transform consumes positive, unscaled directions from a preceding
    optimizer transform and returns ordinary Optax parameter deltas.  It should be
    the final transform in a chain.

    Args:
        learning_rate: Learning rate for Hyperball-selected leaves. May be a scalar
            or Optax schedule.
        weight_decay: Hyperball decay coefficient, corresponding to HeavyBall's
            ``group["weight_decay"]`` argument. May be scalar or schedule.
        weight_decay_mask: Boolean tree/callable selecting leaves or elements that
            receive the decay term. Defaults to all non-auxiliary leaves.
        hyperball_mask: Boolean tree/callable selecting leaves optimized by
            Hyperball. Defaults to rank >= 2 leaves, matching HeavyBall's matrix
            routing in ``HyperBallAdamW``.
        weight_dimension_numbers: Matrix axes or convolution groups for each sphere.
            With explicit layouts, unspecified leaves default to the auxiliary step.
        fallback_learning_rate: Learning rate for non-Hyperball leaves. Defaults to
            ``learning_rate``.
        fallback_weight_decay: If True, non-Hyperball leaves receive ordinary
            decoupled AdamW-style decay inside the returned parameter delta.
            Defaults to False so `weight_decay` is fully swapped into Hyperball
            rather than retained as ordinary decay on fallback leaves.
        caution: If True, applies cautious update masking before Hyperball
            normalization. When the caller passes ``grad=...`` through Optax extra
            args, that raw gradient is used for the sign test; otherwise the current
            transformed direction is used.
        cautious_weight_decay: If True, applies decay elementwise only where
            ``sign(param) == sign(direction)``.
        eps: Minimum direction norm divisor.
        axis_name: Named map axes that partition a logical matrix; omit for
            global JAX arrays and exclude replica or independent-layer axes.

    Returns:
        A terminal ``GradientTransformationExtraArgs``.
    """
    _validate_positive_static_scalar("eps", eps)
    if isinstance(weight_decay, (int, float)):
        _validate_nonnegative_static_scalar("weight_decay", weight_decay)

    def routes(params):
        if weight_dimension_numbers is None:
            layouts = jax.tree.map(lambda _: None, params)
            default = _default_rank2_hyperball_mask
        else:
            layouts = _get_dimension_numbers(weight_dimension_numbers, params)

            def default(p):
                return _make_dimension_numbers_mask(layouts, p)

        mask = _resolve_mask(hyperball_mask, params, default)
        return layouts, mask

    def init_fn(params: optax.Params) -> HyperballState:
        _require_trainable_tree(params, caller="apply_hyperball")
        _reject_complex_tree(params, "Hyperball")
        layouts, mask = routes(params)
        return HyperballState(
            count=jnp.zeros([], dtype=jnp.int32),
            init_norm=jax.tree.map(
                lambda p, d, h: _initial_radius(p, d, h, axis_name),
                params,
                layouts,
                mask,
                is_leaf=_is_aux_leaf,
            ),
        )

    def update_fn(
        updates: optax.Updates,
        state: optax.OptState,
        params: optax.Params | None = None,
        **extra_args: Any,
    ) -> tuple[optax.Updates, optax.OptState]:
        _reject_complex_tree(updates, "Hyperball")
        if params is not None:
            _reject_complex_tree(params, "Hyperball")
        if params is None:
            raise ValueError("`params` must be provided to `apply_hyperball`.")

        hyperball_state = cast(HyperballState, state)

        lr_step = _resolve_scalar(learning_rate, hyperball_state.count)
        fallback_lr_step = (
            lr_step
            if fallback_learning_rate is None
            else _resolve_scalar(fallback_learning_rate, hyperball_state.count)
        )
        wd_step = _resolve_scalar(weight_decay, hyperball_state.count)

        layouts, resolved_hyperball_mask = routes(params)
        resolved_weight_decay_mask = _resolve_mask(
            weight_decay_mask, params, _all_true_mask
        )
        raw_grad = extra_args.get("grad")
        if raw_grad is None:
            raw_grad = extra_args.get("raw_gradients")

        new_updates = jax.tree.map(
            lambda u, p, n, g, layout, hbm, wdm: _hyperball_leaf_update(
                u,
                p,
                n,
                g,
                layout,
                hbm,
                wdm,
                learning_rate=lr_step,
                fallback_learning_rate=fallback_lr_step,
                weight_decay=wd_step,
                caution=caution,
                cautious_weight_decay=cautious_weight_decay,
                fallback_weight_decay=fallback_weight_decay,
                eps=eps,
                axis_name=axis_name,
            ),
            updates,
            params,
            hyperball_state.init_norm,
            updates if raw_grad is None else raw_grad,
            layouts,
            resolved_hyperball_mask,
            resolved_weight_decay_mask,
            is_leaf=_is_aux_leaf,
        )
        count_inc = _safe_increment(hyperball_state.count)
        return new_updates, HyperballState(
            count=count_inc, init_norm=hyperball_state.init_norm
        )

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


# Semantic alias: the transform consumes an unscaled direction and applies the
# Hyperball geometry.  It is still terminal and must not be followed by a learning
# rate scale transform.
scale_by_hyperball = apply_hyperball


def _build_unscaled_adam_branch(
    *,
    b1: jax.typing.ArrayLike,
    b2: jax.typing.ArrayLike,
    eps: jax.typing.ArrayLike,
    eps_root: jax.typing.ArrayLike = 0.0,
    mu_dtype: MomentStorage,
    nesterov: bool,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    axis_name: str | None = None,
    key: jax.Array,
) -> optax.GradientTransformation:
    """Build the unscaled Adam fallback branch used by Hyperball wrappers."""
    return scale_by_adam(
        b1=b1,
        b2=b2,
        eps=eps,
        eps_root=eps_root,
        mu_dtype=mu_dtype,
        weight_decay=0.0,
        weight_decay_mask=None,
        nesterov=nesterov,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        axis_name=axis_name,
        key=key,
    )


def _chain_hyperball(caution, direction, terminal):
    chain = optax.chain(direction, terminal)
    if not caution:
        return chain

    def update(updates, state, params=None, **extra_args):
        extra_args.setdefault("raw_gradients", updates)
        return chain.update(updates, state, params, **extra_args)

    return optax.GradientTransformationExtraArgs(chain.init, update)


def _partitioned_matrix_hyperball(
    *,
    matrix_label: str,
    matrix_branch: optax.GradientTransformation,
    adam_branch: optax.GradientTransformation,
    param_labels: Any,
    default_hyperball_mask: MaskOrFn,
    weight_dimension_numbers: WeightDimNumOrFn,
    learning_rate: optax.ScalarOrSchedule,
    fallback_learning_rate: optax.ScalarOrSchedule,
    weight_decay: optax.ScalarOrSchedule,
    weight_decay_mask: MaskOrFn,
    hyperball_mask: MaskOrFn,
    fallback_weight_decay: bool,
    caution: bool,
    cautious_weight_decay: bool,
    hyperball_eps: float,
    axis_name: str | None,
) -> optax.GradientTransformationExtraArgs:
    """Assemble a matrix/Adam partition followed by terminal Hyperball."""
    resolved_hyperball_mask = (
        hyperball_mask if hyperball_mask is not None else default_hyperball_mask
    )
    partitioned_updates = optax.partition(
        transforms={
            matrix_label: matrix_branch,
            "adam": adam_branch,
        },
        param_labels=param_labels,
    )

    return _chain_hyperball(
        caution,
        partitioned_updates,
        apply_hyperball(
            learning_rate=learning_rate,
            fallback_learning_rate=fallback_learning_rate,
            weight_decay=weight_decay,
            weight_decay_mask=weight_decay_mask,
            hyperball_mask=resolved_hyperball_mask,
            weight_dimension_numbers=weight_dimension_numbers,
            fallback_weight_decay=fallback_weight_decay,
            caution=caution,
            cautious_weight_decay=cautious_weight_decay,
            eps=hyperball_eps,
            axis_name=axis_name,
        ),
    )


def adamw_hyperball(
    learning_rate: optax.ScalarOrSchedule,
    b1: jax.typing.ArrayLike = 0.9,
    b2: jax.typing.ArrayLike = 0.999,
    eps: jax.typing.ArrayLike = 1e-8,
    eps_root: jax.typing.ArrayLike = 0.0,
    mu_dtype: MomentStorage = None,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: MaskOrFn = None,
    *,
    hyperball_mask: MaskOrFn = None,
    weight_dimension_numbers: WeightDimNumOrFn | None = None,
    fallback_learning_rate: optax.ScalarOrSchedule | None = None,
    fallback_weight_decay: bool = False,
    caution: bool = False,
    cautious_weight_decay: bool = False,
    hyperball_eps: float = 1e-12,
    nesterov: bool = False,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    axis_name: str | None = None,
    key: jax.Array | None = None,
) -> optax.GradientTransformationExtraArgs:
    """Adam with Hyperball replacing decoupled weight decay on selected leaves."""
    return _chain_hyperball(
        caution,
        scale_by_adam(
            b1=b1,
            b2=b2,
            eps=eps,
            eps_root=eps_root,
            mu_dtype=mu_dtype,
            weight_decay=0.0,
            weight_decay_mask=None,
            nesterov=nesterov,
            use_magma=use_magma,
            magma_p=magma_p,
            magma_tau=magma_tau,
            axis_name=axis_name,
            key=key,
        ),
        apply_hyperball(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            weight_decay_mask=weight_decay_mask,
            hyperball_mask=hyperball_mask,
            weight_dimension_numbers=weight_dimension_numbers,
            fallback_learning_rate=fallback_learning_rate,
            fallback_weight_decay=fallback_weight_decay,
            caution=caution,
            cautious_weight_decay=cautious_weight_decay,
            eps=hyperball_eps,
            axis_name=axis_name,
        ),
    )


def muon_hyperball(
    learning_rate: optax.ScalarOrSchedule,
    ns_coeffs: optax_muon.MuonNsCoeffs = MUON_NS_COEFFS,
    ns_iters: jax.typing.ArrayLike = 5,
    beta1: jax.typing.ArrayLike = 0.95,
    eps: jax.typing.ArrayLike = 1e-8,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: MaskOrFn = None,
    mu_dtype: MomentStorage = None,
    *,
    nesterov: bool = True,
    adaptive: bool = False,
    preconditioning: MuonPreconditioning = "frobenius",
    momentum_accumulator: MomentumAccumulator = "ema",
    adam_b1: jax.typing.ArrayLike = 0.9,
    adam_b2: jax.typing.ArrayLike = 0.999,
    adam_eps: jax.typing.ArrayLike | None = None,
    adam_eps_root: jax.typing.ArrayLike = 0.0,
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    muon_weight_dimension_numbers: optax_muon.WeightDimNumOrFn | None = None,
    consistent_rms: jax.typing.ArrayLike | None = None,
    orthogonalize_fn: optax_muon.OrthogonalizeFn = (
        optax_muon.orthogonalize_via_newton_schulz
    ),
    hyperball_mask: MaskOrFn = None,
    hyperball_dimension_numbers: WeightDimNumOrFn | None = None,
    fallback_weight_decay: bool = False,
    caution: bool = False,
    cautious_weight_decay: bool = False,
    hyperball_eps: float = 1e-12,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    axis_name: str | None = None,
    key: jax.Array | None = None,
    adam_nesterov: bool | None = False,
) -> optax.GradientTransformationExtraArgs:
    """Muon/Adam partition with Hyperball replacing decoupled weight decay.

    By default, Hyperball is applied to the same leaves routed to Muon. Adam
    fallback leaves receive ordinary Adam-style parameter deltas unless
    `fallback_weight_decay=True`.
    """
    if adam_learning_rate is None:
        adam_learning_rate = learning_rate

    key_muon, key_adam = jax.random.split(_fresh_prng_key(key), 2)

    partition = _make_matrix_partition_fns(muon_weight_dimension_numbers, "muon")
    muon_branch = optax_muon._build_unscaled_muon_branch(
        ns_coeffs=ns_coeffs,
        ns_iters=ns_iters,
        beta1=beta1,
        eps=eps,
        mu_dtype=mu_dtype,
        nesterov=nesterov,
        adaptive=adaptive,
        preconditioning=preconditioning,
        weight_dimension_numbers=partition.masked_specs,
        orthogonalize_fn=orthogonalize_fn,
        momentum_accumulator=momentum_accumulator,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        consistent_rms=consistent_rms,
        weight_decay=0.0,
        weight_decay_mask=None,
        axis_name=axis_name,
        key=key_muon,
    )
    adam_branch = _build_unscaled_adam_branch(
        b1=adam_b1,
        b2=adam_b2,
        eps=eps if adam_eps is None else adam_eps,
        eps_root=adam_eps_root,
        mu_dtype=mu_dtype,
        nesterov=nesterov if adam_nesterov is None else adam_nesterov,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        axis_name=axis_name,
        key=key_adam,
    )

    return _partitioned_matrix_hyperball(
        matrix_label="muon",
        matrix_branch=muon_branch,
        adam_branch=adam_branch,
        param_labels=partition.labels,
        default_hyperball_mask=partition.default_mask,
        weight_dimension_numbers=partition.resolve
        if hyperball_dimension_numbers is None
        else hyperball_dimension_numbers,
        learning_rate=learning_rate,
        fallback_learning_rate=adam_learning_rate,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        hyperball_mask=hyperball_mask,
        fallback_weight_decay=fallback_weight_decay,
        caution=caution,
        cautious_weight_decay=cautious_weight_decay,
        hyperball_eps=hyperball_eps,
        axis_name=axis_name,
    )


def track3_hyperball(
    method: Literal["adam", "muon", "normuon"],
    learning_rate: optax.ScalarOrSchedule,
    *,
    weight_dimension_numbers: WeightDimNumOrFn,
    auxiliary_optimizer: optax.GradientTransformation,
) -> optax.GradientTransformationExtraArgs:
    """Track 3 hidden-matrix direction with the caller's auxiliary optimizer.

    Pass matrix layouts for hidden projections and None for embeddings, gains,
    biases or readout. To match the author's (out, in) matrices, assign output
    features to the layout's reduction_axis (matrix rows) and input features
    to output_axis (columns). The auxiliary transform owns its learning-rate schedule.
    Auxinax performs Newton-Schulz in FP32 and anchors radii to initialization.
    """
    partition = _make_matrix_partition_fns(
        weight_dimension_numbers, method, "auxiliary"
    )
    if method == "adam":
        direction = scale_by_adam(b1=0.9, b2=0.95)
    elif method in ("muon", "normuon"):
        direction = scale_by_normuon(
            ns_coeffs=(2.0, -1.5, 0.5),
            ns_iters=12,
            beta1=0.95,
            beta2=0.95 if method == "normuon" else None,
            eps=1e-10,
            normalization_axis="auto",
            normalization_rescale="track3",
            bias_correction=False,
            weight_dimension_numbers=partition.masked_specs,
        )
    else:
        raise ValueError(f"Unknown Track 3 Hyperball method {method!r}")
    projected = optax.chain(
        direction,
        apply_hyperball(
            learning_rate,
            weight_dimension_numbers=partition.masked_specs,
            eps=1e-10,
        ),
    )
    # A distinct label is required even when Adam supplies both directions.
    return optax.partition(
        {method: projected, "auxiliary": auxiliary_optimizer}, partition.labels
    )


def rmnp_hyperball(
    learning_rate: optax.ScalarOrSchedule,
    beta: jax.typing.ArrayLike = 0.95,
    eps: jax.typing.ArrayLike = 1e-12,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: MaskOrFn = None,
    mu_dtype: MomentStorage = None,
    *,
    nesterov: bool = True,
    adaptive: bool = False,
    momentum_accumulator: MomentumAccumulator = "heavy_ball",
    adam_b1: jax.typing.ArrayLike = 0.9,
    adam_b2: jax.typing.ArrayLike = 0.999,
    adam_eps: jax.typing.ArrayLike = 1e-8,
    adam_eps_root: jax.typing.ArrayLike = 0.0,
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    rmnp_weight_dimension_numbers: WeightDimNumOrFn | None = None,
    consistent_rms: jax.typing.ArrayLike | None = None,
    hyperball_mask: MaskOrFn = None,
    hyperball_dimension_numbers: WeightDimNumOrFn | None = None,
    fallback_weight_decay: bool = False,
    caution: bool = False,
    cautious_weight_decay: bool = False,
    hyperball_eps: float = 1e-12,
    axis_name: str | None = None,
    key: jax.Array | None = None,
    adam_nesterov: bool | None = None,
) -> optax.GradientTransformationExtraArgs:
    """RMNP/Adam partition with Hyperball replacing decoupled weight decay.

    By default, Hyperball is applied to the same leaves routed to RMNP. Adam
    fallback leaves receive ordinary Adam-style parameter deltas unless
    `fallback_weight_decay=True`.
    """
    if adam_learning_rate is None:
        adam_learning_rate = learning_rate

    key_rmnp, key_adam = jax.random.split(_fresh_prng_key(key), 2)

    partition = _make_matrix_partition_fns(rmnp_weight_dimension_numbers, "rmnp")
    rmnp_branch = _build_unscaled_rmnp_branch(
        beta=beta,
        eps=eps,
        mu_dtype=mu_dtype,
        nesterov=nesterov,
        adaptive=adaptive,
        momentum_accumulator=momentum_accumulator,
        weight_dimension_numbers=partition.masked_specs,
        consistent_rms=consistent_rms,
        key=key_rmnp,
    )
    adam_branch = _build_unscaled_adam_branch(
        b1=adam_b1,
        b2=adam_b2,
        eps=adam_eps,
        eps_root=adam_eps_root,
        mu_dtype=mu_dtype,
        nesterov=nesterov if adam_nesterov is None else adam_nesterov,
        key=key_adam,
    )

    return _partitioned_matrix_hyperball(
        matrix_label="rmnp",
        matrix_branch=rmnp_branch,
        adam_branch=adam_branch,
        param_labels=partition.labels,
        default_hyperball_mask=partition.default_mask,
        weight_dimension_numbers=partition.resolve
        if hyperball_dimension_numbers is None
        else hyperball_dimension_numbers,
        learning_rate=learning_rate,
        fallback_learning_rate=adam_learning_rate,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        hyperball_mask=hyperball_mask,
        fallback_weight_decay=fallback_weight_decay,
        caution=caution,
        cautious_weight_decay=cautious_weight_decay,
        hyperball_eps=hyperball_eps,
        axis_name=axis_name,
    )


def kron_hyperball(
    learning_rate: optax.ScalarOrSchedule = 0.001,
    b1: float = 0.9,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: MaskOrFn = None,
    preconditioner_update_probability: optax.ScalarOrSchedule = _DEFAULT_KRON_SCHEDULE,
    max_size_triangular: int = 8192,
    max_skew_triangular: float = 1.0,
    min_ndim_triangular: int = 2,
    memory_save_mode: str | None = None,
    whiten_grad: bool = True,
    update_preconditioner_first: bool = True,
    preconditioner_lr: float = 0.1,
    preconditioner_init_scale: float | None = None,
    mu_dtype: MomentStorage = None,
    precond_dtype: str | jnp.dtype | None = None,
    precond_update_precision: str | None = "highest",
    precond_grads_precision: str | None = "highest",
    scanned_layers: optax.Params | None = None,
    lax_map_scanned_layers: bool = False,
    lax_map_batch_size: int = 8,
    preconditioner_mode: str | PreconditionerMode = PreconditionerMode.Q0P5EQ1P5,
    beta_lipschitz: float = 0.9,
    track_lipschitz: bool = True,
    damping: float = 1e-9,
    grad_clip_max_amps: float | tuple[float, float] = (2.0, 10.0),
    grad_clip_mode: str | GradClipMode = GradClipMode.PER_TENSOR_RMS,
    raw_global_grad_clip: float | None = None,
    permissive_spike_protection: bool = True,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    axis_name: str | None = None,
    key: jax.Array | None = None,
    *,
    hyperball_mask: MaskOrFn = None,
    weight_dimension_numbers: WeightDimNumOrFn | None = None,
    fallback_weight_decay: bool = False,
    caution: bool = False,
    cautious_weight_decay: bool = False,
    hyperball_eps: float = 1e-12,
) -> optax.GradientTransformationExtraArgs:
    """PSGD Kron with Hyperball replacing decoupled weight decay."""
    kron_transform = scale_by_kron(
        b1=b1,
        preconditioner_update_probability=preconditioner_update_probability,
        max_size_triangular=max_size_triangular,
        max_skew_triangular=max_skew_triangular,
        min_ndim_triangular=min_ndim_triangular,
        memory_save_mode=memory_save_mode,
        whiten_grad=whiten_grad,
        update_preconditioner_first=update_preconditioner_first,
        preconditioner_lr=preconditioner_lr,
        preconditioner_init_scale=preconditioner_init_scale,
        mu_dtype=mu_dtype,
        precond_dtype=precond_dtype,
        precond_update_precision=precond_update_precision,
        precond_grads_precision=precond_grads_precision,
        scanned_layers=scanned_layers,
        lax_map_scanned_layers=lax_map_scanned_layers,
        lax_map_batch_size=lax_map_batch_size,
        preconditioner_mode=preconditioner_mode,
        beta_lipschitz=beta_lipschitz,
        track_lipschitz=track_lipschitz,
        damping=damping,
        grad_clip_max_amps=grad_clip_max_amps,
        grad_clip_mode=grad_clip_mode,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        weight_decay=0.0,
        weight_decay_mask=None,
        axis_name=axis_name,
        key=key,
    )
    tx = _chain_hyperball(
        caution,
        optax.GradientTransformation(kron_transform.init, kron_transform.update),
        apply_hyperball(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            weight_decay_mask=weight_decay_mask,
            hyperball_mask=hyperball_mask,
            weight_dimension_numbers=weight_dimension_numbers,
            fallback_weight_decay=fallback_weight_decay,
            caution=caution,
            cautious_weight_decay=cautious_weight_decay,
            eps=hyperball_eps,
            axis_name=axis_name,
        ),
    )
    return _with_kron_clip(
        tx,
        raw_global_grad_clip,
        axis_name,
        permissive_spike_protection,
        preconditioner_update_probability,
        lambda state: state[0].count,
    )


def prism_hyperball(
    learning_rate: optax.ScalarOrSchedule,
    b1: float = 0.95,
    gamma: float = 1.0,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: MaskOrFn = None,
    ns_iters: int = 5,
    ns_coeffs: optax_muon.MuonNsCoeffs = MUON_NS_COEFFS,
    mode: str = "original",
    preconditioning: MuonPreconditioning = "frobenius",
    inv_steps: int = 6,
    inv_eps: float = 1e-5,
    inv_scale: float = 1.001,
    eps_gram: float = 1e-6,
    gamma_l: float | None = None,
    gamma_r: float | None = None,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
    nesterov: bool = True,
    shape_nesterov: bool = True,
    bias_correction: bool = False,
    momentum_accumulator: MomentumAccumulator = "ema",
    grad_clip_max_amps: float | tuple[float, float] | None = (2.0, 10.0),
    raw_global_grad_clip: float | None = None,
    permissive_spike_protection: bool = True,
    mu_dtype: MomentStorage = None,
    axis_name: str | None = None,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    key: jax.Array | None = None,
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps: float = 1e-8,
    prism_weight_dimension_numbers: WeightDimNumOrFn | None = None,
    *,
    hyperball_mask: MaskOrFn = None,
    hyperball_dimension_numbers: WeightDimNumOrFn | None = None,
    caution: bool = False,
    cautious_weight_decay: bool = False,
    hyperball_eps: float = 1e-12,
    fallback_weight_decay: bool = False,
    adam_nesterov: bool | None = None,
) -> optax.GradientTransformationExtraArgs:
    """PRISM/Adam partition with Hyperball replacing decoupled weight decay.

    By default, the Hyperball projection is applied to the same leaves routed to
    PRISM; Adam fallback leaves receive ordinary Adam-style parameter deltas.
    """
    key_prism, key_adam = jax.random.split(_fresh_prng_key(key), 2)
    if adam_learning_rate is None:
        adam_learning_rate = learning_rate

    partition = _make_matrix_partition_fns(prism_weight_dimension_numbers, "prism")
    prism_branch = _build_unscaled_prism_branch(
        b1=b1,
        gamma=gamma,
        ns_iters=ns_iters,
        ns_coeffs=ns_coeffs,
        mode=mode,
        preconditioning=preconditioning,
        inv_steps=inv_steps,
        inv_eps=inv_eps,
        inv_scale=inv_scale,
        eps_gram=eps_gram,
        gamma_l=gamma_l,
        gamma_r=gamma_r,
        precision=precision,
        nesterov=nesterov,
        shape_nesterov=shape_nesterov,
        bias_correction=bias_correction,
        momentum_accumulator=momentum_accumulator,
        mu_dtype=mu_dtype,
        grad_clip_max_amps=grad_clip_max_amps,
        weight_dimension_numbers=partition.masked_specs,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        weight_decay=0.0,
        weight_decay_mask=None,
        axis_name=axis_name,
        key=key_prism,
    )
    adam_branch = _build_unscaled_adam_branch(
        b1=adam_b1,
        b2=adam_b2,
        eps=adam_eps,
        mu_dtype=mu_dtype,
        nesterov=nesterov if adam_nesterov is None else adam_nesterov,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        axis_name=axis_name,
        key=key_adam,
    )

    tx = _partitioned_matrix_hyperball(
        matrix_label="prism",
        matrix_branch=prism_branch,
        adam_branch=adam_branch,
        param_labels=partition.labels,
        default_hyperball_mask=partition.default_mask,
        weight_dimension_numbers=partition.resolve
        if hyperball_dimension_numbers is None
        else hyperball_dimension_numbers,
        learning_rate=learning_rate,
        fallback_learning_rate=adam_learning_rate,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        hyperball_mask=hyperball_mask,
        fallback_weight_decay=fallback_weight_decay,
        caution=caution,
        cautious_weight_decay=cautious_weight_decay,
        hyperball_eps=hyperball_eps,
        axis_name=axis_name,
    )
    return _with_global_clip(
        tx, raw_global_grad_clip, axis_name, permissive_spike_protection
    )


def _partitioned_aurora_hyperball(
    *,
    riemannian: bool,
    learning_rate: optax.ScalarOrSchedule,
    b1: float,
    weight_decay: optax.ScalarOrSchedule,
    weight_decay_mask: MaskOrFn,
    pp_iterations: int,
    pp_beta: float,
    outer_steps: int,
    cg_steps: int,
    riemannian_eta: float,
    retraction_steps: int,
    polar_ns_iters: AuroraPolarSteps,
    polar_compute_dtype: jax.typing.DTypeLike,
    polar_output_dtype: jax.typing.DTypeLike,
    precision: jax.lax.PrecisionLike,
    eps: float,
    nesterov: bool,
    shape_nesterov: bool,
    bias_correction: bool,
    momentum_accumulator: MomentumAccumulator,
    grad_clip_max_amps: float | tuple[float, float] | None,
    raw_global_grad_clip: float | None,
    permissive_spike_protection: bool,
    mu_dtype: MomentStorage,
    axis_name: str | None,
    use_magma: bool,
    magma_p: float,
    magma_tau: float,
    guard_nonfinite: bool,
    key: jax.Array | None,
    adam_learning_rate: optax.ScalarOrSchedule | None,
    adam_b1: float,
    adam_b2: float,
    adam_eps: float,
    aurora_weight_dimension_numbers: AuroraWeightDimNumOrFn | None,
    hyperball_mask: MaskOrFn,
    hyperball_dimension_numbers: WeightDimNumOrFn | None,
    caution: bool,
    cautious_weight_decay: bool,
    hyperball_eps: float,
    fallback_weight_decay: bool,
) -> optax.GradientTransformationExtraArgs:
    key_aurora, key_adam = jax.random.split(_fresh_prng_key(key), 2)
    if adam_learning_rate is None:
        adam_learning_rate = learning_rate

    partition = _make_matrix_partition_fns(
        aurora_weight_dimension_numbers,
        "aurora",
    )

    aurora_transform = _build_unscaled_aurora_branch(
        riemannian=riemannian,
        b1=b1,
        weight_decay=0.0,
        weight_decay_mask=None,
        pp_iterations=pp_iterations,
        pp_beta=pp_beta,
        outer_steps=outer_steps,
        cg_steps=cg_steps,
        riemannian_eta=riemannian_eta,
        retraction_steps=retraction_steps,
        polar_ns_iters=polar_ns_iters,
        polar_compute_dtype=polar_compute_dtype,
        polar_output_dtype=polar_output_dtype,
        precision=precision,
        eps=eps,
        nesterov=nesterov,
        shape_nesterov=shape_nesterov,
        bias_correction=bias_correction,
        momentum_accumulator=momentum_accumulator,
        grad_clip_max_amps=grad_clip_max_amps,
        mu_dtype=mu_dtype,
        axis_name=axis_name,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        guard_nonfinite=guard_nonfinite,
        key=key_aurora,
        weight_dimension_numbers=partition.masked_specs,
    )
    adam_branch = _build_unscaled_adam_branch(
        b1=adam_b1,
        b2=adam_b2,
        eps=adam_eps,
        mu_dtype=mu_dtype,
        nesterov=nesterov,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        axis_name=axis_name,
        key=key_adam,
    )

    tx = _partitioned_matrix_hyperball(
        matrix_label="aurora",
        matrix_branch=aurora_transform,
        adam_branch=adam_branch,
        param_labels=partition.labels,
        default_hyperball_mask=partition.default_mask,
        weight_dimension_numbers=partition.resolve
        if hyperball_dimension_numbers is None
        else hyperball_dimension_numbers,
        learning_rate=learning_rate,
        fallback_learning_rate=adam_learning_rate,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        hyperball_mask=hyperball_mask,
        fallback_weight_decay=fallback_weight_decay,
        caution=caution,
        cautious_weight_decay=cautious_weight_decay,
        hyperball_eps=hyperball_eps,
        axis_name=axis_name,
    )
    return _with_global_clip(
        tx, raw_global_grad_clip, axis_name, permissive_spike_protection
    )


def aurora_hyperball(
    learning_rate: optax.ScalarOrSchedule,
    b1: float = 0.95,
    weight_decay: optax.ScalarOrSchedule = 0.025,
    weight_decay_mask: MaskOrFn = None,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    polar_ns_iters: AuroraPolarSteps = "cans12",
    polar_compute_dtype: jax.typing.DTypeLike = jnp.float32,
    polar_output_dtype: jax.typing.DTypeLike = jnp.float32,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
    eps: float = 1e-7,
    nesterov: bool = True,
    shape_nesterov: bool = True,
    bias_correction: bool = False,
    momentum_accumulator: MomentumAccumulator = "ema",
    grad_clip_max_amps: float | tuple[float, float] | None = (2.0, 10.0),
    raw_global_grad_clip: float | None = None,
    permissive_spike_protection: bool = True,
    mu_dtype: MomentStorage = None,
    axis_name: str | None = None,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    guard_nonfinite: bool = True,
    key: jax.Array | None = None,
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps: float = 1e-8,
    aurora_weight_dimension_numbers: AuroraWeightDimNumOrFn | None = None,
    *,
    hyperball_mask: MaskOrFn = None,
    hyperball_dimension_numbers: WeightDimNumOrFn | None = None,
    caution: bool = False,
    cautious_weight_decay: bool = False,
    hyperball_eps: float = 1e-12,
    fallback_weight_decay: bool = False,
) -> optax.GradientTransformationExtraArgs:
    """Aurora/Adam partition with Hyperball replacing decoupled weight decay."""
    return _partitioned_aurora_hyperball(
        riemannian=False,
        learning_rate=learning_rate,
        b1=b1,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        pp_iterations=pp_iterations,
        pp_beta=pp_beta,
        outer_steps=3,
        cg_steps=20,
        riemannian_eta=0.1,
        retraction_steps=2,
        polar_ns_iters=polar_ns_iters,
        polar_compute_dtype=polar_compute_dtype,
        polar_output_dtype=polar_output_dtype,
        precision=precision,
        eps=eps,
        nesterov=nesterov,
        shape_nesterov=shape_nesterov,
        bias_correction=bias_correction,
        momentum_accumulator=momentum_accumulator,
        grad_clip_max_amps=grad_clip_max_amps,
        raw_global_grad_clip=raw_global_grad_clip,
        permissive_spike_protection=permissive_spike_protection,
        mu_dtype=mu_dtype,
        axis_name=axis_name,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        guard_nonfinite=guard_nonfinite,
        key=key,
        adam_learning_rate=adam_learning_rate,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
        adam_eps=adam_eps,
        aurora_weight_dimension_numbers=aurora_weight_dimension_numbers,
        hyperball_mask=hyperball_mask,
        hyperball_dimension_numbers=hyperball_dimension_numbers,
        caution=caution,
        cautious_weight_decay=cautious_weight_decay,
        hyperball_eps=hyperball_eps,
        fallback_weight_decay=fallback_weight_decay,
    )


def riemannian_aurora_hyperball(
    learning_rate: optax.ScalarOrSchedule,
    b1: float = 0.95,
    weight_decay: optax.ScalarOrSchedule = 0.025,
    weight_decay_mask: MaskOrFn = None,
    outer_steps: int = 3,
    cg_steps: int = 20,
    riemannian_eta: float = 0.1,
    retraction_steps: int = 2,
    polar_ns_iters: AuroraPolarSteps = "cans12",
    polar_compute_dtype: jax.typing.DTypeLike = jnp.float32,
    polar_output_dtype: jax.typing.DTypeLike = jnp.float32,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
    eps: float = 1e-7,
    nesterov: bool = True,
    shape_nesterov: bool = True,
    bias_correction: bool = False,
    momentum_accumulator: MomentumAccumulator = "ema",
    grad_clip_max_amps: float | tuple[float, float] | None = (2.0, 10.0),
    raw_global_grad_clip: float | None = None,
    permissive_spike_protection: bool = True,
    mu_dtype: MomentStorage = None,
    axis_name: str | None = None,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    guard_nonfinite: bool = True,
    key: jax.Array | None = None,
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps: float = 1e-8,
    aurora_weight_dimension_numbers: AuroraWeightDimNumOrFn | None = None,
    *,
    hyperball_mask: MaskOrFn = None,
    hyperball_dimension_numbers: WeightDimNumOrFn | None = None,
    caution: bool = False,
    cautious_weight_decay: bool = False,
    hyperball_eps: float = 1e-12,
    fallback_weight_decay: bool = False,
) -> optax.GradientTransformationExtraArgs:
    """Riemannian-Aurora/Adam partition with Hyperball projection."""
    return _partitioned_aurora_hyperball(
        riemannian=True,
        learning_rate=learning_rate,
        b1=b1,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        pp_iterations=2,
        pp_beta=0.5,
        outer_steps=outer_steps,
        cg_steps=cg_steps,
        riemannian_eta=riemannian_eta,
        retraction_steps=retraction_steps,
        polar_ns_iters=polar_ns_iters,
        polar_compute_dtype=polar_compute_dtype,
        polar_output_dtype=polar_output_dtype,
        precision=precision,
        eps=eps,
        nesterov=nesterov,
        shape_nesterov=shape_nesterov,
        bias_correction=bias_correction,
        momentum_accumulator=momentum_accumulator,
        grad_clip_max_amps=grad_clip_max_amps,
        raw_global_grad_clip=raw_global_grad_clip,
        permissive_spike_protection=permissive_spike_protection,
        mu_dtype=mu_dtype,
        axis_name=axis_name,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        guard_nonfinite=guard_nonfinite,
        key=key,
        adam_learning_rate=adam_learning_rate,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
        adam_eps=adam_eps,
        aurora_weight_dimension_numbers=aurora_weight_dimension_numbers,
        hyperball_mask=hyperball_mask,
        hyperball_dimension_numbers=hyperball_dimension_numbers,
        caution=caution,
        cautious_weight_decay=cautious_weight_decay,
        hyperball_eps=hyperball_eps,
        fallback_weight_decay=fallback_weight_decay,
    )


hyperball_riemannian_aurora = riemannian_aurora_hyperball


__all__ = [
    "HyperballState",
    "adamw_hyperball",
    "apply_hyperball",
    "aurora_hyperball",
    "hyperball_riemannian_aurora",
    "kron_hyperball",
    "muon_hyperball",
    "prism_hyperball",
    "riemannian_aurora_hyperball",
    "rmnp_hyperball",
    "scale_by_hyperball",
    "track3_hyperball",
    "validate_hyperball_radii",
]
