"""AdamW variants with FP32 moments, stochastic BF16 storage, state codecs, and Magma support."""

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.optim.cautious import cautious_preconditioner
from auxinax.optim.codecs import (
    CodecRole,
    EncodedStateLeaf,
    MomentStorage,
    PairedStateCodec,
    StateCodec,
    _encode_fallback_leaf,
    _init_fallback_leaf,
    _resolve_moment_storage,
)
from auxinax.optim.magma import apply_magma_internal, validate_magma_args
from auxinax.utils import (
    AxisName,
    _add_decayed_weights,
    _apply_weight_decay_tree,
    _bias_correction,
    _fresh_prng_key,
    _has_nonzero_or_scheduled,
    _init_magma_state,
    _is_aux_leaf,
    _momentum_grad_scale,
    _reject_complex_tree,
    _require_trainable_tree,
    _resolve_mask,
    _resolve_scalar,
    _safe_increment,
    _squared_magnitude_f32,
    _unzip_leaf_tuple_tree,
    _validate_beta_static_scalar,
    _validate_nonnegative_static_scalar,
    zeros_like_preserving_sharding,
)


def _has_complex_fallback(codec: StateCodec) -> bool:
    if isinstance(codec, PairedStateCodec):
        return _has_complex_fallback(codec.mu) or _has_complex_fallback(codec.nu)
    fb = codec.fallback_dtype
    return fb is not None and bool(jnp.issubdtype(fb, jnp.complexfloating))


def _is_storage_spec_leaf(x: Any) -> bool:
    return x is None or isinstance(x, StateCodec)


def _compressed_second_moment(nu) -> bool:
    return isinstance(nu, EncodedStateLeaf) or nu.dtype.itemsize < 4


def _supported_momentum(mu, nu, b2):
    # With positive b2, an exact zero variance implies zero past gradients.
    # Rounding just the variance to zero would amplify stale momentum by 1/eps.
    lost = (nu == 0) & (b2 > 0) & jnp.isfinite(mu)
    return jnp.where(lost, 0, mu)


@jax.jit(static_argnames=("compressed_nu",))
def _adam_step(
    g: jax.Array,
    mu_prev: jax.Array,
    nu_prev: jax.Array,
    b1_f32: jax.Array,
    b2_f32: jax.Array,
    mu_weight: jax.Array,
    nu_weight: jax.Array,
    mu_bc_factor: jax.Array,
    nu_bc_factor: jax.Array,
    mu_bc_factor_next: jax.Array | None,
    eps_f32: jax.Array,
    eps_root_f32: jax.Array,
    *,
    compressed_nu: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute one direction before narrowing either moment for storage."""
    complex_moment = jnp.issubdtype(g.dtype, jnp.complexfloating) or jnp.issubdtype(
        mu_prev.dtype, jnp.complexfloating
    )
    dtype = jnp.complex64 if complex_moment else jnp.float32
    g_f32 = g.astype(dtype)
    mu_prev = mu_prev.astype(dtype)
    nu_prev = nu_prev.astype(jnp.float32)
    if compressed_nu:
        mu_prev = _supported_momentum(mu_prev, nu_prev, b2_f32)
    weighted_square = _squared_magnitude_f32(g_f32, weight=nu_weight)
    mu_f32 = b1_f32 * mu_prev + mu_weight * g_f32
    nu_f32 = b2_f32 * nu_prev + weighted_square
    if mu_bc_factor_next is not None:
        mu_hat = (
            b1_f32 * (mu_f32 / mu_bc_factor_next) + (mu_weight / mu_bc_factor) * g_f32
        )
    else:
        mu_hat = mu_f32 / mu_bc_factor
    # The uncorrected moment and its corrected root can both fit in FP32
    # even when the corrected second moment itself overflows.
    root = jnp.sqrt(nu_f32 + eps_root_f32 * nu_bc_factor) * jax.lax.rsqrt(nu_bc_factor)
    adam_u = mu_hat / (root + eps_f32)
    return adam_u, mu_f32, nu_f32


class ScaleByAdamState(NamedTuple):
    """State for the Adam algorithm."""

    count: jax.Array  # shape=(), dtype=jnp.int32.
    mu: optax.Updates
    nu: optax.Updates
    magma_s: Any
    key: jax.Array


def _moment_keys(
    state: ScaleByAdamState,
    storage: Any,
    *,
    per_leaf: bool,
    use_magma: bool,
) -> tuple[Any, Any, Any, Any]:
    """Preserve the independent streams of plain, per-leaf, and Magma updates."""
    specs, tree = jax.tree.flatten(storage, is_leaf=_is_storage_spec_leaf)

    def needs_key(moments: Any, role: CodecRole) -> bool:
        for spec, leaf in zip(specs, tree.flatten_up_to(moments), strict=True):
            if isinstance(leaf, EncodedStateLeaf):
                if spec.needs_prng_key(role):
                    return True
            elif not _is_aux_leaf(leaf) and leaf.dtype == jnp.bfloat16:
                return True
        return False

    mu_sr = needs_key(state.mu, "mu")
    nu_sr = needs_key(state.nu, "nu")
    next_key = state.key
    magma_key = mu_key = nu_key = None
    if use_magma:
        next_key, sr_key, magma_key = jax.random.split(state.key, 3)
        if mu_sr or nu_sr:
            mu_key, nu_key = jax.random.split(sr_key)
    elif mu_sr or nu_sr:
        if per_leaf:
            mu_key, nu_key, next_key = jax.random.split(state.key, 3)
        else:
            next_key, sr_key = jax.random.split(state.key)
            mu_key, nu_key = jax.random.split(sr_key)

    def split(key: jax.Array | None, needed: bool) -> Any:
        if not needed:
            return tree.unflatten([None] * len(specs))
        assert key is not None
        return tree.unflatten(jax.random.split(key, len(specs)))

    return next_key, magma_key, split(mu_key, mu_sr), split(nu_key, nu_sr)


def scale_by_adam(
    b1: jax.typing.ArrayLike = 0.9,
    b2: jax.typing.ArrayLike = 0.999,
    eps: jax.typing.ArrayLike = 1e-8,
    eps_root: jax.typing.ArrayLike = 0.0,
    mu_dtype: MomentStorage = None,
    *,
    leaf_storage: Any | None = None,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    nesterov: bool = False,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    axis_name: str | None = None,
    key: jax.Array | None = None,
) -> optax.GradientTransformation:
    r"""Rescale updates according to the Adam algorithm.

    See :func:`optax.adam` for more details. When ``b2 > 0`` and a compressed
    or low-precision second moment decodes to zero, discard stale finite
    momentum at that coordinate before adding the current gradient. The
    bias-correction schedule continues.

    Args:
        b1: Decay rate for the exponentially weighted average of grads.
        b2: Decay rate for the exponentially weighted average of squared grads.
        eps: Term added to the denominator to improve numerical stability.
        eps_root: Term added to the denominator inside the square-root to improve
            numerical stability when backpropagating gradients through the rescaling.
        mu_dtype: Optional dtype or :class:`StateCodec` for Adam state storage.
            Real dtypes are used for both first and second moments; complex first
            moments keep a real second-moment tree.
        leaf_storage: Optional prefix PyTree overriding moment storage per leaf.
            ``None`` leaves inherit ``mu_dtype``; explicit dtypes or
            :class:`StateCodec` instances override individual leaves or subtrees.
        weight_decay: Optional decoupled weight decay applied inside this transform
            when `params` are provided. Public `adamw` only passes nonzero decay here
            when `use_magma=True`; otherwise it applies decay as a separate transform.
        weight_decay_mask: A tree with same structure as (or a prefix of) the params PyTree,
            or a Callable that returns such a pytree given the params/updates.
            The leaves should be booleans, `True` for leaves/subtrees you want to
            apply the weight decay to, and `False` for those you want to skip.
        nesterov: Whether to use Nesterov momentum. The variant of Adam with
            Nesterov momentum is described in [Dozat 2016]
        use_magma: If True, applies Momentum-aligned gradient masking (Magma).
        magma_p: Survival probability for the block-wise Bernoulli masking.
            Dictates the likelihood (0.0 <= p <= 1.0) that a parameter block's update
            survives at a given step. A value of 1.0 effectively bypasses stochastic
            dropping (though Magma EMA damping still applies). The paper uses 0.5.
        magma_tau: Temperature parameter for the alignment sigmoid. Default is 2.0.
        axis_name: Named axis that shards the parameters under `vmap` or
            `shard_map`. Read only when `use_magma=True`: Magma reduces its
            alignment statistics over the axis and draws one mask for all shards.
        key: Initial PRNG seed for Magma's Bernoulli sampling and stochastic storage.

    Returns:
        A :class:`optax.GradientTransformation` object.

    Reference:
        Joo, T., Xia, W., Kim, C., Zhang, M., & Ie, E. (2026).
        On Surprising Effectiveness of Masking Updates in Adaptive Optimizers.
        arXiv preprint arXiv:2602.15322.
    """

    _validate_beta_static_scalar("b1", b1)
    _validate_beta_static_scalar("b2", b2)
    _validate_nonnegative_static_scalar("eps", eps)
    _validate_nonnegative_static_scalar("eps_root", eps_root)
    resolved_mu_storage = _resolve_moment_storage(
        mu_dtype,
        allow_ema_codec=True,
        allow_split_codec=True,
        caller="scale_by_adam",
    )
    assert resolved_mu_storage is not None

    has_codec = isinstance(resolved_mu_storage, StateCodec)
    resolved_leaf_storage: Any | None = None
    if leaf_storage is not None:

        def _validate_spec(spec: Any) -> Any:
            if spec is None:
                return None
            return _resolve_moment_storage(
                spec,
                allow_ema_codec=True,
                allow_split_codec=True,
                caller="scale_by_adam",
            )

        resolved_leaf_storage = jax.tree.map(
            _validate_spec, leaf_storage, is_leaf=_is_storage_spec_leaf
        )
        has_codec = has_codec or any(
            isinstance(spec, StateCodec)
            for spec in jax.tree.leaves(
                resolved_leaf_storage, is_leaf=_is_storage_spec_leaf
            )
        )

    if use_magma:
        validate_magma_args(magma_p, magma_tau)
        if has_codec:
            raise ValueError(
                "scale_by_adam does not support use_magma=True with a StateCodec."
            )

    default_fallback_dtype = (
        jnp.dtype(jnp.float32)
        if isinstance(resolved_mu_storage, StateCodec)
        else resolved_mu_storage
    )

    def _expand_storage(tree: Any) -> Any:
        if resolved_leaf_storage is None:
            return jax.tree.map(
                lambda _: resolved_mu_storage, tree, is_leaf=_is_aux_leaf
            )

        def _expand_subtree(spec: Any, subtree: Any) -> Any:
            target = resolved_mu_storage if spec is None else spec
            return jax.tree.map(lambda _: target, subtree, is_leaf=_is_aux_leaf)

        return jax.tree.map(
            _expand_subtree,
            resolved_leaf_storage,
            tree,
            is_leaf=_is_storage_spec_leaf,
        )

    def _init_leaf(p: Any, spec: Any) -> tuple[Any, Any]:
        if _is_aux_leaf(p):
            return p, p
        if isinstance(spec, StateCodec):
            if jnp.issubdtype(p.dtype, jnp.complexfloating):
                _reject_complex_tree(p, "scale_by_adam with a StateCodec")
            return (
                spec.init_leaf(p, role="mu", resolved_fallback=default_fallback_dtype),
                spec.init_leaf(p, role="nu", resolved_fallback=default_fallback_dtype),
            )
        nu_dtype = jnp.float32 if jnp.issubdtype(spec, jnp.complexfloating) else spec
        return _init_fallback_leaf(p, spec), zeros_like_preserving_sharding(p, nu_dtype)

    def init_fn(params):
        _require_trainable_tree(params, caller="scale_by_adam")
        mapped = jax.tree.map(
            _init_leaf, params, _expand_storage(params), is_leaf=_is_aux_leaf
        )
        mu, nu = _unzip_leaf_tuple_tree(mapped, 2, like=params, is_leaf=_is_aux_leaf)
        return ScaleByAdamState(
            count=jnp.zeros([], jnp.int32),
            mu=mu,
            nu=nu,
            magma_s=_init_magma_state(params) if use_magma else (),
            key=_fresh_prng_key(key),
        )

    def _apply_decay(adam_updates: Any, count: jax.Array, params: Any) -> Any:
        if not _has_nonzero_or_scheduled(weight_decay):
            return adam_updates
        if params is None:
            raise ValueError(
                "`params` must be provided to `scale_by_adam.update` when "
                "`weight_decay` is nonzero or scheduled."
            )
        wd_step = _resolve_scalar(weight_decay, count)
        resolved_mask = _resolve_mask(weight_decay_mask, params)
        if resolved_mask is None:
            resolved_mask = jax.tree.map(
                lambda _: True,
                params,
                is_leaf=_is_aux_leaf,
            )
        return _apply_weight_decay_tree(
            adam_updates,
            params,
            wd_step,
            resolved_mask,
            is_leaf=_is_aux_leaf,
        )

    def update_fn(updates, state, params=None):
        count_inc = _safe_increment(state.count)
        b1_f32 = jnp.asarray(b1, dtype=jnp.float32)
        b2_f32 = jnp.asarray(b2, dtype=jnp.float32)
        eps_f32 = jnp.asarray(eps, dtype=jnp.float32)
        eps_root_f32 = jnp.asarray(eps_root, dtype=jnp.float32)
        mu_weight = _momentum_grad_scale(b1, "ema")
        nu_weight = _momentum_grad_scale(b2, "ema")
        mu_bc_factor = _bias_correction(b1, count_inc)
        nu_bc_factor = _bias_correction(b2, count_inc)
        mu_bc_factor_next = (
            _bias_correction(b1, _safe_increment(count_inc)) if nesterov else None
        )
        storage = _expand_storage(updates)
        next_key, magma_key, mu_keys, nu_keys = _moment_keys(
            state,
            storage,
            per_leaf=has_codec or resolved_leaf_storage is not None,
            use_magma=use_magma,
        )

        def _update_leaf(g: Any, mu: Any, nu: Any, spec: Any, k_mu: Any, k_nu: Any):
            if _is_aux_leaf(g) or _is_aux_leaf(mu) or _is_aux_leaf(nu):
                return g, mu, nu, mu
            if isinstance(spec, StateCodec):
                if jnp.issubdtype(g.dtype, jnp.complexfloating):
                    _reject_complex_tree(g, "scale_by_adam with a StateCodec")
                m = spec.decode_leaf(mu, role="mu")
                v = spec.decode_leaf(nu, role="nu")
            else:
                m, v = mu, nu
            direction, m, v = _adam_step(
                g,
                m,
                v,
                b1_f32,
                b2_f32,
                mu_weight,
                nu_weight,
                mu_bc_factor,
                nu_bc_factor,
                mu_bc_factor_next,
                eps_f32,
                eps_root_f32,
                compressed_nu=_compressed_second_moment(nu),
            )
            if isinstance(spec, StateCodec):
                mu_next = spec.encode_leaf(m, mu, role="mu", key=k_mu)
                nu_next = spec.encode_leaf(v, nu, role="nu", key=k_nu)
            else:
                mu_next = _encode_fallback_leaf(m, mu, key=k_mu)
                nu_next = _encode_fallback_leaf(v, nu, key=k_nu)
            return direction, mu_next, nu_next, m if use_magma else None

        mapped = jax.tree.map(
            _update_leaf,
            updates,
            state.mu,
            state.nu,
            storage,
            mu_keys,
            nu_keys,
            is_leaf=_is_aux_leaf,
        )
        direction, mu, nu, mu_f32 = _unzip_leaf_tuple_tree(
            mapped, 4, like=updates, is_leaf=_is_aux_leaf
        )
        direction = _apply_decay(direction, state.count, params)
        magma_s = state.magma_s
        if use_magma:
            direction, magma_s = apply_magma_internal(
                raw_gradients=updates,
                first_moments=mu_f32,
                base_updates=direction,
                magma_s_prev=magma_s,
                key=magma_key,
                p=magma_p,
                tau=magma_tau,
                axis_name=axis_name,
            )
        return direction, ScaleByAdamState(
            count=count_inc, mu=mu, nu=nu, magma_s=magma_s, key=next_key
        )

    return optax.GradientTransformation(init_fn, update_fn)


def adamw(
    learning_rate: optax.ScalarOrSchedule,
    b1: jax.typing.ArrayLike = 0.9,
    b2: jax.typing.ArrayLike = 0.999,
    eps: jax.typing.ArrayLike = 1e-8,
    eps_root: jax.typing.ArrayLike = 0.0,
    mu_dtype: MomentStorage = None,
    weight_decay: optax.ScalarOrSchedule = 1e-4,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    *,
    nesterov: bool = False,
    caution: bool = False,
    partition_axis_names: AxisName | None = None,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    axis_name: str | None = None,
    key: jax.Array | None = None,
) -> optax.GradientTransformationExtraArgs:
    r"""Adam with weight decay regularization.

    AdamW uses weight decay to regularize learning towards small weights, as
    this leads to better generalization. In SGD you can also use L2 regularization
    to implement this as an additive loss term, however L2 regularization
    does not behave as intended for adaptive gradient algorithms such as Adam,
    see [Loshchilov et al, 2019].

    Let :math:`\alpha_t` represent the learning rate and :math:`\beta_1, \beta_2`,
    :math:`\varepsilon`, :math:`\bar{\varepsilon}` represent the arguments
    ``b1``, ``b2``, ``eps`` and ``eps_root`` respectively. The learning rate is
    indexed by :math:`t` since the learning rate may also be provided by a
    schedule function. Let :math:`\lambda` be the weight decay and
    :math:`\theta_t` the parameter vector at time :math:`t`.

    The ``init`` function of this optimizer initializes an internal state
    :math:`S_0 := (m_0, v_0) = (0, 0)`, representing initial estimates for the
    first and second moments. In practice these values are stored as pytrees
    containing all zeros, with the same shape as the model updates.
    At step :math:`t`, the ``update`` function of this optimizer takes as
    arguments the incoming gradients :math:`g_t`, the optimizer state :math:`S_t`
    and the parameters :math:`\theta_t` and computes updates :math:`u_t` and
    new state :math:`S_{t+1}`. Thus, for :math:`t > 0`, we have,

    .. math::

      \begin{align*}
        m_t &\leftarrow \beta_1 \cdot m_{t-1} + (1-\beta_1) \cdot g_t \\
        v_t &\leftarrow \beta_2 \cdot v_{t-1} + (1-\beta_2) \cdot {g_t}^2 \\
        \hat{m}_t &\leftarrow m_t / {(1-\beta_1^t)} \\
        \hat{v}_t &\leftarrow v_t / {(1-\beta_2^t)} \\
        u_t &\leftarrow -\alpha_t \cdot \left( \hat{m}_t / \left({\sqrt{\hat{v}_t
        + \bar{\varepsilon}} + \varepsilon} \right) + \lambda \theta_{t} \right)\\
        S_t &\leftarrow (m_t, v_t).
      \end{align*}

    This implementation can incorporate a momentum a la Nesterov introduced by
    [Dozat 2016]. The resulting optimizer is then often referred as NAdamW.
    With the keyword argument `nesterov=True`, the optimizer uses Nesterov
    momentum, replacing the above :math:`\hat{m}_t` with

    .. math::
        \hat{m}_t \leftarrow
          \beta_1 m_t / {(1-\beta_1^{t+1})} + (1 - \beta_1) g_t / {(1-\beta_1^t)}.

    Args:
        learning_rate: A global scaling factor, either fixed or evolving along
            iterations with a scheduler, see :func:`optax.scale_by_learning_rate`.
        b1: Exponential decay rate to track the first moment of past gradients.
        b2: Exponential decay rate to track the second moment of past gradients.
        eps: A small constant applied to denominator outside of the square root
            (as in the Adam paper) to avoid dividing by zero when rescaling.
        eps_root: A small constant applied to denominator inside the square root (as
            in RMSProp), to avoid dividing by zero when rescaling. This is needed for
            instance when computing (meta-)gradients through Adam.
        mu_dtype: Storage dtype of both moments. `None` stores float32 whatever
            the dtype of `params`. The moments are computed in float32 and, for
            `jnp.bfloat16`, rounded stochastically when stored. A complex
            `mu_dtype` applies to the first moment; the second stays float32.
        weight_decay: Strength of the weight decay regularization. Note that this
            weight decay is multiplied with the learning rate. This is consistent
            with other frameworks such as PyTorch, but different from
            (Loshchilov et al, 2019) where the weight decay is only multiplied with
            the "schedule multiplier", but not the base learning rate.
        weight_decay_mask: A tree with same structure as (or a prefix of) the params PyTree,
            or a Callable that returns such a pytree given the params/updates.
            The leaves should be booleans, `True` for leaves/subtrees you want to
            apply the weight decay to, and `False` for those you want to skip. Note
            that the Adam gradient transformations are applied to all parameters.
        nesterov: Whether to use Nesterov momentum. The solver with
            nesterov=True is equivalent to the :func:`optax.nadamw` optimizer. This
            modification is described in [Dozat 2016].
        caution: If True, wraps :func:`scale_by_adam` in
            :func:`cautious_preconditioner` prior to decoupled weight decay
            (C-AdamW, Liang et al., 2024). Cannot be combined with
            ``use_magma=True`` or complex parameters / ``mu_dtype``.
        partition_axis_names: Named sharding axis or axes over which each
            parameter tensor is partitioned inside a manual map (such as
            ``shard_map``) when ``caution=True``. Rejected when ``caution=False``.
        use_magma: If True, applies Momentum-aligned gradient masking (Magma).
            The conditional expected multiplier on the proposed update is magma_p
            times the current alignment score.
        magma_p: Survival probability for the block-wise Bernoulli masking.
            Dictates the likelihood (0.0 <= p <= 1.0) that a parameter block's update
            survives at a given step. A value of 1.0 effectively bypasses stochastic
            dropping (though Magma EMA damping still applies). The paper uses 0.5.
        magma_tau: Temperature parameter for the alignment sigmoid. Default is 2.0.
        axis_name: Named axis that shards the parameters under `vmap` or
            `shard_map`. Read only when `use_magma=True`: Magma reduces its
            alignment statistics over the axis and draws one mask for all shards.
        key: Initial PRNG seed for Magma's Bernoulli sampling.

    Returns:
        The corresponding :class:`optax.GradientTransformationExtraArgs`.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from auxinax import adamw, apply_updates
        >>> def f(x): return jnp.sum(x ** 2)  # simple quadratic function
        >>> solver = adamw(learning_rate=0.003)
        >>> params = jnp.array([1., 2., 3.])
        >>> print('Objective function: ', f(params))
        Objective function:  14.0
        >>> opt_state = solver.init(params)
        >>> for _ in range(5):
        ...  grad = jax.grad(f)(params)
        ...  updates, opt_state = solver.update(grad, opt_state, params)
        ...  params = apply_updates(params, updates, stochastic=False)
        ...  print('Objective function: {:.2E}'.format(f(params)))
        Objective function: 1.40E+01
        Objective function: 1.39E+01
        Objective function: 1.39E+01
        Objective function: 1.39E+01
        Objective function: 1.38E+01

    References:
        Loshchilov et al, `Decoupled Weight Decay
        Regularization <https://arxiv.org/abs/1711.05101>`_, 2019

        Dozat, `Incorporating Nesterov Momentum into Adam
        <https://openreview.net/pdf?id=OM0jvwB8jIp57ZJjtNEZ>`_, 2016

        Joo, T., Xia, W., Kim, C., Zhang, M., & Ie, E. (2026).
        On Surprising Effectiveness of Masking Updates in Adaptive Optimizers.
        arXiv preprint arXiv:2602.15322.

        Liang, K., Chen, L., Liu, B., & Liu, Q. (2024).
        Cautious Optimizers: Improving Training with One Line of Code.
        arXiv preprint arXiv:2411.16085.

    .. seealso::
        The related functions :func:`optax.adam` and :func:`optax.nadamw`.
    """
    resolved_storage = _resolve_moment_storage(
        mu_dtype,
        allow_ema_codec=True,
        allow_split_codec=True,
        caller="adamw",
    )
    if type(caution) is not bool:
        raise TypeError(f"caution must be a bool, got {type(caution).__name__}.")
    if not caution and partition_axis_names is not None:
        raise ValueError("partition_axis_names is only supported when caution=True.")
    if caution:
        if use_magma:
            raise ValueError("caution=True cannot be combined with use_magma=True.")
        if axis_name is not None:
            raise ValueError(
                "axis_name is only used when use_magma=True; pass "
                "partition_axis_names for sharded cautious AdamW."
            )
        if isinstance(resolved_storage, StateCodec):
            if _has_complex_fallback(resolved_storage):
                raise ValueError("caution=True does not support complex mu_dtype.")
        elif resolved_storage is not None and jnp.issubdtype(
            resolved_storage, jnp.complexfloating
        ):
            raise ValueError("caution=True does not support complex mu_dtype.")

    direction_transform: optax.GradientTransformation = scale_by_adam(
        b1=b1,
        b2=b2,
        eps=eps,
        eps_root=eps_root,
        mu_dtype=mu_dtype,
        weight_decay=weight_decay if use_magma else 0.0,
        weight_decay_mask=weight_decay_mask if use_magma else None,
        nesterov=nesterov,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        axis_name=axis_name,
        key=key,
    )
    if caution:
        direction_transform = cautious_preconditioner(
            direction_transform,
            partition_axis_names=partition_axis_names,
        )

    components: list[optax.GradientTransformation] = [direction_transform]

    if _has_nonzero_or_scheduled(weight_decay) and not use_magma:
        components.append(_add_decayed_weights(weight_decay, weight_decay_mask))

    components.append(optax.scale_by_learning_rate(learning_rate))
    return optax.chain(*components)
