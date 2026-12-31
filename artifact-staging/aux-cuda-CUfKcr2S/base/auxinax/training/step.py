"""Functional update helpers for plan-aware optimizers.

Loss functions return real objectives. For complex parameters these steps
conjugate JAX cotangents to obtain Euclidean gradients. Pass Euclidean
gradients directly when calling ``OptimizerBundle.update`` yourself.
"""

from __future__ import annotations

import fnmatch
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral, Real
from typing import Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax

from auxinax.optim.sam import add_perturbation, global_l2_norm, sam_perturbation
from auxinax.utils import (
    _AUXINAX_SKIP_FILE_PREFIXES,
    _UNSET,
    _run_if,
    _select_scalar,
    _tree_inexact_all_finite,
    astype_preserving_sharding,
    with_reference_sharding,
    zeros_like_preserving_sharding,
)

from . import flora
from ._precision import (
    _ema_value,
    _MasterStoragePolicy,
    _online_mean,
    _validate_split_optimizer_state,
    gradient_leaf_dtype,
    uses_master_params,
)
from ._protocols import CombinableTrainingPlanProtocol, TrainingPlanProtocol
from .averaging import AveragingState, _reseed_averaging_state
from .builders import _advance_schedule_clocks
from .config import (
    AccumulationConfig,
    AccumulationState,
    ASAMConfig,
    LossBundle,
    LossScaleState,
    OptimizerBundle,
    PrecisionConfig,
    RNGStreams,
    SAMConfig,
    StepCounter,
    StepCounters,
    TrainState,
)
from .groups import QUANT_PARAM_TERMS
from .transforms import (
    AlwaysSkipNonFiniteState,
    _all_partitions_finite,
    _zero_unless,
    zeros_like_accumulator,
)
from .update_status import (
    UpdateStatus,
    _pending_microsteps,
    _validate_window_position,
    _wrapped_states,
)
from .validation import _path_to_string


class SAMStepInfo(NamedTuple):
    """Diagnostics returned by a two-pass SAM/ASAM update."""

    loss: Any
    perturbed_loss: Any
    aux: Any | None
    perturbed_aux: Any | None
    grad_norm: Any
    perturbation_norm: Any


class StatefulStepInfo(NamedTuple):
    """Diagnostics returned by a model-state-aware update.

    ``all_finite`` is true when the gradients and the candidate update were
    finite and committed. ``grads_finite`` includes the primary loss and the unscaled gradients.
    ``update_applied`` reports whether parameters changed: it is false while an
    accumulation window is incomplete and when an update is rejected.
    """

    value: Any
    proposed_model_state: Any | None
    all_finite: Any
    forward_key: Any | None
    grads_finite: Any = None
    update_applied: Any = None
    quantization_key: Any | None = None


class StatefulSAMStepInfo(NamedTuple):
    """Diagnostics returned by a stateful SAM/ASAM update."""

    loss: Any
    perturbed_loss: Any
    aux: Any | None
    perturbed_aux: Any | None
    proposed_model_state: Any | None
    perturbed_model_state: Any | None
    grad_norm: Any
    perturbation_norm: Any
    all_finite: Any
    failed_pass: Any
    sam_key: Any | None
    update_applied: Any = None
    quantization_key: Any | None = None


class AccumulatingLossBundleInfo(NamedTuple):
    """Diagnostics returned by an exact accumulated ``LossBundle`` step."""

    loss_bundle: LossBundle
    update_applied: Any
    all_finite: Any


ModelStateAggregator = Callable[[Any | None, Any | None], Any | None]

WindowStateReduction = Literal["mean", "max", "min", "latest", "keep"]
StepStateReduction = (
    Literal["replace", "max", "min", "keep"] | tuple[Literal["ema"], float]
)
LeafStateReduction = (
    Literal["latest", "mean", "max", "window_max", "min", "window_min", "keep"]
    | tuple[Literal["ema"], float]
    | tuple[WindowStateReduction, StepStateReduction]
)

_WINDOW_REDUCTIONS = frozenset({"mean", "max", "min", "latest", "keep"})
_STEP_REDUCTIONS = frozenset({"replace", "max", "min", "keep"})
_LEAF_REDUCTION_SHORTHANDS: dict[str, tuple[str, str]] = {
    "latest": ("latest", "replace"),
    "mean": ("mean", "replace"),
    "max": ("max", "max"),
    "window_max": ("max", "replace"),
    "min": ("min", "min"),
    "window_min": ("min", "replace"),
    "keep": ("keep", "keep"),
}


def _validate_ema_decay(decay: Any) -> float:
    if isinstance(decay, bool) or not isinstance(decay, Real):
        raise ValueError(
            f"EMA decay must be a finite float in [0.0, 1.0), got {decay!r}."
        )
    value = float(decay)
    if not math.isfinite(value) or value < 0.0 or value >= 1.0:
        raise ValueError(
            f"EMA decay must be a finite float in [0.0, 1.0), got {decay!r}."
        )
    return value


def _normalize_step_reduction(spec: Any) -> str | tuple[str, float]:
    if isinstance(spec, str) and spec in _STEP_REDUCTIONS:
        return spec
    if isinstance(spec, tuple) and len(spec) == 2 and spec[0] == "ema":
        return ("ema", _validate_ema_decay(spec[1]))
    raise ValueError(f"Unsupported step state reduction: {spec!r}.")


def _normalize_leaf_state_reduction(
    spec: Any,
) -> tuple[str, str | tuple[str, float]]:
    if isinstance(spec, str):
        resolved = _LEAF_REDUCTION_SHORTHANDS.get(spec)
        if resolved is None:
            raise ValueError(f"Unsupported leaf state reduction: {spec!r}.")
        return resolved
    if isinstance(spec, tuple) and len(spec) == 2:
        if spec[0] == "ema":
            return ("mean", ("ema", _validate_ema_decay(spec[1])))
        window_reduce, step_update = spec
        if (
            not isinstance(window_reduce, str)
            or window_reduce not in _WINDOW_REDUCTIONS
        ):
            raise ValueError(f"Unsupported window state reduction: {window_reduce!r}.")
        return (window_reduce, _normalize_step_reduction(step_update))
    raise ValueError(f"Unsupported leaf state reduction: {spec!r}.")


def _validate_state_pattern(pattern: str) -> tuple[str, ...]:
    if not pattern:
        raise ValueError("Leaf state aggregator pattern must be non-empty.")
    segments = tuple(pattern.split("."))
    if any(segment == "" for segment in segments):
        raise ValueError(
            f"Leaf state aggregator pattern must not contain empty segments: {pattern!r}."
        )
    return segments


def _match_state_segments(
    pattern_segments: tuple[str, ...], path_segments: tuple[str, ...]
) -> bool:
    s_len = len(path_segments)
    dp = [False] * (s_len + 1)
    dp[0] = True
    for pat in pattern_segments:
        if pat == "**":
            new_dp = [False] * (s_len + 1)
            seen = False
            for idx in range(s_len + 1):
                seen = seen or dp[idx]
                new_dp[idx] = seen
            dp = new_dp
        else:
            new_dp = [False] * (s_len + 1)
            for idx in range(1, s_len + 1):
                if dp[idx - 1] and fnmatch.fnmatchcase(path_segments[idx - 1], pat):
                    new_dp[idx] = True
            dp = new_dp
    return dp[s_len]


def _require_inexact_state_leaf(
    path: tuple[Any, ...], leaf: Any, reduction: str
) -> None:
    if not hasattr(leaf, "dtype") or not jnp.issubdtype(
        jnp.asarray(leaf).dtype, jnp.inexact
    ):
        dtype_name = getattr(leaf, "dtype", type(leaf).__name__)
        raise ValueError(
            f"Leaf state reduction {reduction!r} requires an inexact array leaf at "
            f"{_path_to_string(path)!r}, got {dtype_name}."
        )


@dataclass(frozen=True)
class _LeafStateAggregator:
    """Two-stage per-leaf model-state aggregator (intra-window + inter-step)."""

    default: tuple[str, str | tuple[str, float]]
    rules: tuple[
        tuple[
            tuple[str, ...] | Callable[[tuple[Any, ...], Any], bool],
            tuple[str, str | tuple[str, float]],
        ],
        ...,
    ]

    @property
    def has_non_replace_step_update(self) -> bool:
        if self.default[1] != "replace":
            return True
        return any(spec[1] != "replace" for _, spec in self.rules)

    def _resolve(
        self, path: tuple[Any, ...], leaf: Any
    ) -> tuple[str, str | tuple[str, float]]:
        path_str = _path_to_string(path)
        path_segments = () if not path_str else tuple(path_str.split("."))
        for matcher, spec in self.rules:
            if isinstance(matcher, tuple):
                if _match_state_segments(matcher, path_segments):
                    return spec
            elif bool(matcher(path, leaf)):
                return spec
        return self.default

    def seed_window(self, old_state: Any, proposed: Any) -> Any:
        def _seed(path: tuple[Any, ...], old_leaf: Any, prop_leaf: Any) -> Any:
            if old_leaf is None:
                return None
            if prop_leaf is None:
                return old_leaf
            window_reduce, step_update = self._resolve(path, old_leaf)
            if window_reduce == "mean":
                _require_inexact_state_leaf(path, old_leaf, "mean")
                _require_inexact_state_leaf(path, prop_leaf, "mean")
                prop_leaf = _promote_accumulator(prop_leaf, jnp.float32)
            if isinstance(step_update, tuple):
                _require_inexact_state_leaf(path, old_leaf, "ema")
                _require_inexact_state_leaf(path, prop_leaf, "ema")
            if window_reduce == "keep":
                return old_leaf
            return with_reference_sharding(prop_leaf, old_leaf)

        return jax.tree_util.tree_map_with_path(
            _seed, old_state, proposed, is_leaf=lambda x: x is None
        )

    def reduce_window(self, pending: Any, proposed: Any, window_count: Any) -> Any:
        def _reduce(path: tuple[Any, ...], pend_leaf: Any, prop_leaf: Any) -> Any:
            if pend_leaf is None:
                return None
            if prop_leaf is None:
                return pend_leaf
            window_reduce, _ = self._resolve(path, prop_leaf)
            if window_reduce == "keep":
                return pend_leaf
            if window_reduce == "latest":
                return with_reference_sharding(prop_leaf, pend_leaf)
            if window_reduce == "max":
                return with_reference_sharding(
                    jnp.maximum(pend_leaf, prop_leaf), pend_leaf
                )
            if window_reduce == "min":
                return with_reference_sharding(
                    jnp.minimum(pend_leaf, prop_leaf), pend_leaf
                )
            if window_reduce == "mean":
                _require_inexact_state_leaf(path, pend_leaf, "mean")
                _require_inexact_state_leaf(path, prop_leaf, "mean")
                denom = jnp.maximum(jnp.asarray(window_count, dtype=jnp.float32), 1.0)
                return with_reference_sharding(
                    _online_mean(pend_leaf, prop_leaf, denom), pend_leaf
                )
            raise ValueError(f"Unsupported window state reduction: {window_reduce!r}.")

        return jax.tree_util.tree_map_with_path(
            _reduce, pending, proposed, is_leaf=lambda x: x is None
        )

    def commit_step(self, old_state: Any, window_value: Any) -> Any:
        def _commit(path: tuple[Any, ...], old_leaf: Any, win_leaf: Any) -> Any:
            if old_leaf is None:
                return None
            if win_leaf is None:
                return old_leaf
            window_reduce, step_update = self._resolve(path, old_leaf)
            if window_reduce == "mean":
                _require_inexact_state_leaf(path, old_leaf, "mean")
                _require_inexact_state_leaf(path, win_leaf, "mean")
            if step_update == "keep":
                return old_leaf
            if step_update == "replace":
                return astype_preserving_sharding(win_leaf, old_leaf.dtype, old_leaf)
            if step_update in ("max", "min"):
                reduce = jnp.maximum if step_update == "max" else jnp.minimum
                return astype_preserving_sharding(
                    reduce(old_leaf, win_leaf), old_leaf.dtype, old_leaf
                )
            if isinstance(step_update, tuple) and step_update[0] == "ema":
                _require_inexact_state_leaf(path, old_leaf, "ema")
                _require_inexact_state_leaf(path, win_leaf, "ema")
                return _ema_value(old_leaf, win_leaf, step_update[1])
            raise ValueError(f"Unsupported step state reduction: {step_update!r}.")

        return jax.tree_util.tree_map_with_path(
            _commit, old_state, window_value, is_leaf=lambda x: x is None
        )

    def __call__(self, old: Any | None, new: Any | None) -> Any | None:
        if old is None:
            return new
        if new is None:
            return old
        return self.commit_step(old, new)


def make_leaf_state_aggregator(
    default: LeafStateReduction = "latest",
    *,
    rules: (
        Mapping[str | Callable[[tuple[Any, ...], Any], bool], LeafStateReduction]
        | Sequence[
            tuple[str | Callable[[tuple[Any, ...], Any], bool], LeafStateReduction]
        ]
    ) = (),
) -> ModelStateAggregator:
    """Build a two-stage per-leaf ``model_state`` aggregator.

    Each leaf resolves to a ``(window_reduce, step_update)`` pair matched with
    first-match-wins precedence over ``rules`` (defaulting to ``default``).
    String rule keys match dotted PyTree paths using segment-aware ``*`` and
    ``**`` globs; callable rule keys receive ``(path, leaf)``.
    """

    resolved_default = _normalize_leaf_state_reduction(default)
    if isinstance(rules, Mapping):
        raw_rules: Sequence[Any] = tuple(rules.items())
    elif isinstance(rules, Sequence) and not isinstance(rules, (str, bytes)):
        raw_rules = rules
    else:
        raise ValueError(
            "rules must be a mapping or sequence of (matcher, reduction) pairs."
        )

    compiled_rules: list[
        tuple[
            tuple[str, ...] | Callable[[tuple[Any, ...], Any], bool],
            tuple[str, str | tuple[str, float]],
        ]
    ] = []
    for entry in raw_rules:
        if not isinstance(entry, tuple | list) or len(entry) != 2:
            raise ValueError(
                f"Each leaf state aggregator rule must be a (matcher, reduction) pair, got {entry!r}."
            )
        matcher, spec = entry
        if isinstance(matcher, str):
            compiled_matcher: (
                tuple[str, ...] | Callable[[tuple[Any, ...], Any], bool]
            ) = _validate_state_pattern(matcher)
        elif callable(matcher):
            compiled_matcher = matcher
        else:
            raise ValueError(
                f"Leaf state aggregator rule key must be a path pattern string or callable, got {matcher!r}."
            )
        compiled_rules.append((compiled_matcher, _normalize_leaf_state_reduction(spec)))

    return _LeafStateAggregator(
        default=resolved_default,
        rules=tuple(compiled_rules),
    )


_RNG_STEPS = (
    "make_train_step, make_sam_train_step, "
    "make_stateful_loss_scaled_master_update_step, or make_stateful_sam_step"
)


def _euclidean_gradients(cotangents: Any) -> Any:
    # JAX differentiates a real loss as df/dx - i df/dy for z = x + iy.
    return jax.tree.map(lambda g: g.conj() if jnp.iscomplexobj(g) else g, cotangents)


def _value_and_grad(
    loss_fn: Callable[..., Any], *, has_aux: bool
) -> Callable[..., Any]:
    differentiate = jax.value_and_grad(loss_fn, has_aux=has_aux)

    def evaluate(*args, **kwargs):
        value, cotangents = differentiate(*args, **kwargs)
        return value, _euclidean_gradients(cotangents)

    return evaluate


def make_update_step(
    loss_fn: Callable[..., Any],
    optimizer: OptimizerBundle,
    *,
    has_aux: bool = False,
) -> Callable[..., Any]:
    """Return a one-update function over a trainable PyTree.

    Updates apply directly to the supplied parameters with round-to-nearest.
    This helper keeps no master parameters and applies no loss scaling; use
    ``make_train_step`` to honor the bundle's precision policy.
    """

    _require_unary_projection(optimizer, "make_update_step")
    _check_direct_precision(optimizer, "make_update_step")
    return _direct_update_step(loss_fn, optimizer, has_aux=has_aux)


def _is_lignax_node(node: Any) -> bool:
    mod = type(node).__module__
    return mod == "lignax" or mod.startswith("lignax.")


def _frozen_has_quantized_payload(frozen: Any) -> bool:
    if frozen is None:
        return False
    for node in jax.tree_util.tree_leaves(frozen, is_leaf=_is_lignax_node):
        if _is_lignax_node(node) and any(
            hasattr(leaf, "shape") and hasattr(leaf, "dtype")
            for leaf in jax.tree_util.tree_leaves(node)
        ):
            return True
    return False


def _plan_loss[T](
    plan: CombinableTrainingPlanProtocol, loss_fn: Callable[..., T]
) -> Callable[..., T]:
    if _frozen_has_quantized_payload(getattr(plan, "frozen", None)):
        warnings.warn(
            "Closing over plan.frozen via plan.combine(trainable) embeds quantized "
            "frozen arrays as XLA compile-time constants. Switch to "
            "make_train_step or make_sam_train_step with "
            "init_train_state(bundle, plan.trainable), "
            "loss_fn(model, model_state, key, *batch) -> (loss, model_state), "
            "and step(trainable, step_state, plan.frozen, *batch) under "
            "jax.jit(..., donate_argnums=(0, 1)) so plan.frozen stays a dynamic "
            "non-donated argument.",
            UserWarning,
            skip_file_prefixes=_AUXINAX_SKIP_FILE_PREFIXES,
        )

    def loss(trainable, *args, **kwargs):
        return loss_fn(plan.combine(trainable), *args, **kwargs)

    return loss


def _partitioned_loss[T](loss_fn: Callable[..., T]) -> Callable[..., T]:
    def loss(trainable, state, key, frozen, *args, **kwargs):
        model = jax.tree.map(
            lambda trained, fixed: fixed if trained is None else trained,
            trainable,
            frozen,
            is_leaf=lambda x: x is None,
        )
        return loss_fn(model, state, key, *args, **kwargs)

    return loss


def make_plan_update_step(
    plan: CombinableTrainingPlanProtocol,
    loss_fn: Callable[..., Any],
    optimizer: OptimizerBundle,
    *,
    has_aux: bool = False,
) -> Callable[..., Any]:
    """Return a one-update function whose loss receives ``plan.combine`` output.

    Like ``make_update_step``, it updates the supplied parameters directly.
    """

    _require_unary_projection(optimizer, "make_plan_update_step")
    _check_direct_precision(optimizer, "make_plan_update_step")

    return _direct_update_step(_plan_loss(plan, loss_fn), optimizer, has_aux=has_aux)


def _direct_update_step(
    loss_fn: Callable[..., Any],
    optimizer: OptimizerBundle,
    *,
    has_aux: bool,
) -> Callable[..., Any]:
    value_and_grad = _value_and_grad(loss_fn, has_aux=has_aux)

    def step(trainable, opt_state, *args, **kwargs):
        value, grads = value_and_grad(trainable, *args, **kwargs)
        grads = _guard_objective(
            optimizer, grads, _primary_loss(value, has_aux=has_aux)
        )
        commit = _commit_update(optimizer, trainable, None, opt_state, grads)
        return commit.visible, commit.opt_state, value

    return step


def init_rng_streams(seed: int | Any) -> RNGStreams:
    """Derive named PRNG streams from a root seed/key."""

    root = jax.random.PRNGKey(seed) if isinstance(seed, int) else seed
    forward, sam, stochastic_rounding = jax.random.split(root, 3)
    quantization = jax.random.fold_in(root, 0x5155414E)
    return RNGStreams(
        forward=forward,
        sam=sam,
        stochastic_rounding=stochastic_rounding,
        quantization=quantization,
    )


def init_step_counters() -> StepCounters:
    """Return zeroed canonical training step counters."""

    return StepCounters(
        microstep=jnp.asarray(0, dtype=jnp.int32),
        attempted_update=jnp.asarray(0, dtype=jnp.int32),
        successful_update=jnp.asarray(0, dtype=jnp.int32),
        schedule_step=jnp.asarray(0, dtype=jnp.int32),
        rank_step=jnp.asarray(0, dtype=jnp.int32),
        average_step=jnp.asarray(0, dtype=jnp.int32),
        loss_scale_growth_step=jnp.asarray(0, dtype=jnp.int32),
    )


def init_accumulation_state(
    trainable: Any,
    accumulation: AccumulationConfig,
    *,
    pending_model_state: Any | None = None,
    loss_template: LossBundle | None = None,
    model_state_aggregator: ModelStateAggregator | None = None,
    bundle: OptimizerBundle | None = None,
    exclude_mask: Any | None = None,
) -> AccumulationState:
    """Return an empty accumulation state matching a trainable PyTree.

    For a fixed carry across ``lax.scan`` or checkpoint restore, pass the
    result of ``jax.eval_shape(loss_fn, trainable, *args)`` as ``loss_template``.
    Only its shapes, dtypes and keys are used. Supply the step's leaf state
    aggregator when averaging reduced-precision model state.
    """

    if bundle is not None and exclude_mask is not None:
        raise ValueError(
            "Pass at most one of bundle or exclude_mask to init_accumulation_state."
        )
    resolved_exclude_mask = (
        bundle.flora_exclude_mask if bundle is not None else exclude_mask
    )
    zero_sum = jnp.zeros((), accumulation.accumulate_dtype)
    pending_valid = pending_model_state is not None
    if loss_template is None:
        template = LossBundle(zero_sum, zero_sum, {}, {}, None)
    else:
        template = _promote_loss_bundle(
            jax.tree.map(zeros_like_preserving_sharding, loss_template),
            accumulation.accumulate_dtype,
        )
        if pending_model_state is None:
            pending_model_state = template.new_model_state
    if pending_model_state is not None and isinstance(
        model_state_aggregator, _LeafStateAggregator
    ):
        pending_model_state = model_state_aggregator.seed_window(
            pending_model_state, pending_model_state
        )
    return AccumulationState(
        config=accumulation,
        grad_numerator=flora.init_buffer(
            trainable, accumulation, exclude_mask=resolved_exclude_mask
        )
        if accumulation.flora_rank is not None
        else zeros_like_accumulator(
            trainable,
            accumulation.accumulate_dtype,
        ),
        loss_sum=zero_sum + template.loss_sum,
        normalizer=zero_sum + template.normalizer,
        metric_sums=template.metrics_sums,
        metric_normalizers=template.metric_normalizers,
        aux_sums=template.aux_sums,
        aux_normalizers=template.aux_normalizers,
        microsteps_in_window=jnp.int32(0),
        all_finite=jnp.asarray(True),
        pending_model_state=pending_model_state,
        pending_model_state_valid=jnp.asarray(pending_valid),
    )


def init_train_state(
    bundle: OptimizerBundle,
    trainable: Any,
    *,
    model_state: Any | None = None,
    master_params: Any | None = None,
    optimizer_state: Any | None = None,
    accumulation: AccumulationState | None = None,
    loss_scale: LossScaleState | None = None,
    rng: RNGStreams | None = None,
    rng_seed: int | Any = 0,
    counters: StepCounters | None = None,
    adalora_state: Any | None = None,
    state_policy: Literal[
        "frozen",
        "microbatch_sequential",
        "optimizer_step_aggregate",
        "external",
    ]
    | None = None,
) -> TrainState:
    """Initialize the canonical composite training step state.

    When the policy keeps masters (``bundle.report.precision.master_params``),
    pass ``master_params`` built from the original float32 weights, before
    casting them to the low-precision compute copy: masters built from
    ``trainable`` only upcast values that were already rounded. Supplied masters
    are rejected when the policy keeps none. The optimizer state is
    initialized from the masters when they exist. It accumulates gradients.
    The ``accumulation`` record tracks position and any pending model state.
    Pass the matching ``accumulation`` record
    when supplying an optimizer state partway through a window.
    When ``bundle.accumulation_config.steps > 1``
    and ``model_state`` is provided, ``pending_model_state`` is initialized
    unless ``state_policy`` explicitly opts out (``"frozen"``,
    ``"microbatch_sequential"``, or ``"external"``).
    """

    if state_policy is not None and state_policy not in {
        "frozen",
        "microbatch_sequential",
        "optimizer_step_aggregate",
        "external",
    }:
        raise ValueError(f"unknown model state policy: {state_policy!r}.")
    policy = _MasterStoragePolicy.from_precision(trainable, bundle.precision_config)
    if master_params is None:
        master_params = make_master_params(trainable, bundle.precision_config)
    else:
        _check_master_params(trainable, master_params, bundle.precision_config)
    check_window = optimizer_state is not None or accumulation is not None
    optimizer_params = policy.optimizer_param_template(trainable, master_params)
    if optimizer_state is None:
        optimizer_state = bundle.init(optimizer_params)
        if policy.kind == "split_bf16_int8":
            params_24 = policy.reconstruct_fp32(trainable, master_params)
            optimizer_state = _reseed_averaging_state(
                optimizer_state,
                params_24,
                ema=bundle.ema_config,
                swa=bundle.swa_config,
            )
    if policy.kind == "split_bf16_int8":
        _validate_split_optimizer_state(optimizer_state, caller="init_train_state")
    if accumulation is None:
        pending_template = (
            _zero_model_state_template(model_state)
            if (
                bundle.accumulation_config.steps > 1
                and model_state is not None
                and state_policy in (None, "optimizer_step_aggregate")
            )
            else None
        )
        accumulation = _window_accumulation_state(
            bundle.accumulation_config,
            pending_model_state=pending_template,
        )
    if check_window:
        _validate_window_position(
            optimizer_state,
            accumulation,
            bundle.accumulation_config.steps,
            aggregate=state_policy == "optimizer_step_aggregate"
            and model_state is not None,
        )
    if loss_scale is None:
        loss_scale = init_loss_scale_state(bundle.precision_config)
    return TrainState(
        optimizer_state=optimizer_state,
        model_state=model_state,
        master_params=master_params,
        accumulation=accumulation,
        loss_scale=loss_scale,
        adalora_state=adalora_state,
        counters=init_step_counters() if counters is None else counters,
        rng=init_rng_streams(rng_seed) if rng is None else rng,
    )


def make_master_params(
    trainable: Any,
    precision: PrecisionConfig,
) -> Any | None:
    """Return master params (or split int8 residuals) when the precision policy requires them.

    For full masters, each leaf uses ``precision.master_param_dtype`` promoted
    with the leaf's own dtype. For ``master_params="split"``, BF16 leaves
    receive zeroed ``int8`` residuals and wider leaves receive ``None``.
    """

    return _MasterStoragePolicy.from_precision(trainable, precision).init_aux(trainable)


def init_loss_scale_state(precision: PrecisionConfig) -> LossScaleState | None:
    """Return the initial loss-scaling state for a precision policy."""

    if precision.loss_scale == "none":
        return None
    return LossScaleState(
        loss_scale=jnp.asarray(precision.static_loss_scale, dtype=jnp.float32),
        growth_tracker=jnp.asarray(0, dtype=jnp.int32),
    )


def make_master_update_step(
    loss_fn: Callable[..., Any],
    optimizer: OptimizerBundle,
    *,
    has_aux: bool = False,
) -> Callable[..., Any]:
    """Return an update step that applies optimizer updates to master params.

    The step returns ``(visible, master, opt_state, value)``; ``master`` is
    ``None`` when the policy keeps no masters. Given ``master_params=None``
    under a policy that keeps masters, the step creates them, so pass masters
    from the first call to keep the argument structure stable under JIT. The
    step uses the bundle's gradient guard. For loss scaling use
    ``make_loss_scaled_master_update_step`` or ``make_train_step``.
    """

    _require_unary_projection(optimizer, "make_master_update_step")
    _require_rng_free_rounding(optimizer, "make_master_update_step")
    split_mode = optimizer.precision_config.master_params == "split"
    if split_mode:
        direct_value_and_grad = _value_and_grad(loss_fn, has_aux=has_aux)
    else:
        value_and_grad = _value_and_grad(
            lambda master, visible_template, *args, **kwargs: loss_fn(
                _cast_tree_like(master, visible_template),
                *args,
                **kwargs,
            ),
            has_aux=has_aux,
        )

    def step(visible_params, master_params, opt_state, *args, **kwargs):
        precision = optimizer.precision_config
        master_params = _resolve_master_params(visible_params, master_params, precision)
        if split_mode:
            value, grads = direct_value_and_grad(visible_params, *args, **kwargs)
        else:
            params = visible_params if master_params is None else master_params
            value, grads = value_and_grad(params, visible_params, *args, **kwargs)
        grads = _cast_gradient_tree(grads, precision.gradient_dtype)
        grads = _guard_objective(
            optimizer, grads, _primary_loss(value, has_aux=has_aux)
        )
        commit = _commit_update(
            optimizer, visible_params, master_params, opt_state, grads
        )
        return commit.visible, commit.master, commit.opt_state, value

    return step


class _Commit(NamedTuple):
    visible: Any
    master: Any | None
    opt_state: optax.OptState
    accepted: jax.Array
    status: UpdateStatus


def _committed_slots(state: Any) -> Any:
    """Exclude the dense or sketched buffer that resets at every boundary."""
    if isinstance(state, AveragingState):
        return state._replace(inner_state=_committed_slots(state.inner_state))
    if isinstance(state, (optax.MultiStepsState, flora._FloraSteps)):
        return state.inner_opt_state
    return state


def _commit_update(
    optimizer: OptimizerBundle,
    visible_params: Any,
    master_params: Any | None,
    opt_state: optax.OptState,
    grads: Any,
    grads_finite: jax.Array | None = None,
    *,
    sr_key: jax.Array | None = None,
    frozen: Any = _UNSET,
) -> _Commit:
    """Commit parameters only when the optimizer applies an update.

    Direct helpers rely on the optimizer's guard. Passing ``grads_finite``
    adds a joint vote on projected weights, masters and optimizer slots.

    ``master_params`` is ``None`` for master-free storage, full-precision
    masters for ``"auto"``/``"always"``, or ``int8`` residuals for ``"split"``.
    The returned status describes the optimizer invocation; ``update_applied``
    also requires the result to have been committed.
    """

    is_split = optimizer.precision_config.master_params == "split"
    if is_split:
        _validate_split_optimizer_state(opt_state, caller="_commit_update")
    params = visible_params if is_split or master_params is None else master_params
    accumulates = optimizer.accumulation_config.steps > 1
    bundle_extra_args: dict[str, Any] = {}
    if grads_finite is not None:
        if not accumulates:
            grads = _zero_unless(grads_finite, grads)
        if any(
            isinstance(s, AlwaysSkipNonFiniteState) for s in _wrapped_states(opt_state)
        ):
            bundle_extra_args["_joint_commit"] = "window" if accumulates else "step"
    if optimizer.project_params_takes_frozen:
        bundle_extra_args["frozen"] = frozen
    if is_split:
        bundle_extra_args["master_residuals"] = master_params
    updates, candidate_state, status = optimizer.update_with_status(
        grads, opt_state, params, **bundle_extra_args
    )
    if is_split:
        candidate_visible, candidate_master = optimizer.apply_split_updates(
            visible_params,
            master_params,
            updates,
            key=sr_key,
            stochastic=(optimizer.precision_config.parameter_rounding == "stochastic"),
            frozen=frozen,
        )
    else:
        candidate = _apply_parameter_updates(
            params, updates, optimizer, sr_key, frozen=frozen
        )
        candidate_visible = (
            candidate
            if master_params is None
            else _cast_tree_like(candidate, visible_params)
        )
        candidate_master = None if master_params is None else candidate
    state = candidate_state
    accepted = jnp.asarray(True)
    if grads_finite is not None:
        # A nonfinite accumulator marks an invalid window until the guard
        # discards it. A completed step must have finite optimizer state too.
        finite = ~status.update_applied | _tree_all_finite(
            (candidate_visible, candidate_master)
        )
        slots = _committed_slots(candidate_state) if accumulates else candidate_state
        finite &= status.accumulating | _tree_all_finite(slots)
        accepted = finite if accumulates else grads_finite & finite
        # Materialize the scalar vote once. Inlining the whole finite
        # reduction into every rollback select makes large trees slow to JIT.
        accepted = jax.lax.optimization_barrier(_agree_across_axes(accepted, optimizer))
        state = _select_tree(accepted, candidate_state, opt_state)
        if optimizer.schedule_config.step_counter == "attempt":
            # A rolled-back state still consumes the completed attempt.
            consumed = ~(accepted | status.accumulating)
            state = _advance_schedule_clocks(state, consumed)

    # Even a zero delta can change a latent weight through projection or
    # split-master rounding. Advance the window without touching either copy.
    applied = accepted & status.update_applied
    visible, master = _select_tree(
        applied,
        (candidate_visible, candidate_master),
        (visible_params, master_params),
    )
    status = UpdateStatus(
        accumulating=status.accumulating,
        update_applied=applied,
        window_discarded=jnp.logical_not(jnp.logical_or(status.accumulating, applied)),
        microsteps_in_window=_microsteps_or_zero(state),
    )
    return _Commit(visible, master, state, accepted, status)


def make_loss_scaled_master_update_step(
    loss_fn: Callable[..., Any],
    optimizer: OptimizerBundle,
    *,
    has_aux: bool = False,
) -> Callable[..., Any]:
    """Return a master-parameter step with static/dynamic loss scaling.

    The step returns ``(visible, master, opt_state, loss_scale, value,
    all_finite)``. ``master`` is ``None`` when the policy keeps no masters.
    Masters and loss-scale state passed as ``None`` are created on that call,
    which changes the argument structure; pass them from the first call to
    avoid retracing under JIT. A nonfinite primary loss or unscaled gradient
    lowers a dynamic loss scale and invalidates the window. A nonfinite
    candidate update rolls back the parameters and optimizer state without
    lowering the scale.
    """

    _require_unary_projection(optimizer, "make_loss_scaled_master_update_step")
    _require_rng_free_rounding(optimizer, "make_loss_scaled_master_update_step")
    _check_accumulation_guard(optimizer, "make_loss_scaled_master_update_step")
    split_mode = optimizer.precision_config.master_params == "split"
    if split_mode:
        direct_scaled_value_and_grad = _value_and_grad(
            lambda visible, loss_scale, *args, **kwargs: _scale_loss_value(
                loss_fn(visible, *args, **kwargs),
                loss_scale,
                has_aux=has_aux,
            ),
            has_aux=True,
        )
    else:
        scaled_value_and_grad = _value_and_grad(
            lambda master, visible_template, loss_scale, *args, **kwargs: (
                _scale_loss_value(
                    loss_fn(
                        _cast_tree_like(master, visible_template),
                        *args,
                        **kwargs,
                    ),
                    loss_scale,
                    has_aux=has_aux,
                )
            ),
            has_aux=True,
        )

    def step(
        visible_params,
        master_params,
        opt_state,
        loss_scale_state,
        *args,
        **kwargs,
    ):
        precision = optimizer.precision_config
        master_params = _resolve_master_params(visible_params, master_params, precision)
        if loss_scale_state is None:
            loss_scale_state = init_loss_scale_state(precision)
        scale = _current_loss_scale(loss_scale_state, precision)
        if split_mode:
            (_, value), scaled_grads = direct_scaled_value_and_grad(
                visible_params,
                scale,
                *args,
                **kwargs,
            )
        else:
            (_, value), scaled_grads = scaled_value_and_grad(
                visible_params if master_params is None else master_params,
                visible_params,
                scale,
                *args,
                **kwargs,
            )
        grads, grads_finite = _unscale_gradients(
            optimizer, scaled_grads, scale, _primary_loss(value, has_aux=has_aux)
        )
        commit = _commit_update(
            optimizer,
            visible_params,
            master_params,
            opt_state,
            grads,
            grads_finite,
            sr_key=None,
        )
        loss_scale_state = _updated_loss_scale_state(
            loss_scale_state,
            grads_finite=grads_finite,
            accepted=commit.accepted,
            precision=precision,
        )
        return (
            commit.visible,
            commit.master,
            commit.opt_state,
            loss_scale_state,
            value,
            jnp.logical_and(grads_finite, commit.accepted),
        )

    return step


def make_stateful_loss_scaled_master_update_step(
    plan: CombinableTrainingPlanProtocol,
    loss_fn: Callable[..., tuple[Any, Any | None]],
    optimizer: OptimizerBundle,
    *,
    state_policy: Literal[
        "frozen",
        "microbatch_sequential",
        "optimizer_step_aggregate",
        "external",
    ] = "frozen",
    has_aux: bool = False,
    model_state_aggregator: ModelStateAggregator | None = None,
    pass_quantization_key: bool = False,
) -> Callable[..., Any]:
    """Return a model-state/RNG-aware master step with loss scaling.

    The step returns ``(visible, master, opt_state, model_state, loss_scale,
    rng, info)``; ``master`` is ``None`` when the policy keeps no masters.
    Masters and loss-scale state passed as ``None`` are created on that call;
    pass them from the first call to avoid retracing under JIT. With
    ``parameter_rounding="stochastic"``, rounding keys come from
    ``rng.stochastic_rounding``, which advances only when parameters change.
    """

    _require_unary_projection(optimizer, "make_stateful_loss_scaled_master_update_step")
    if (
        optimizer.accumulation_config.steps > 1
        and state_policy == "optimizer_step_aggregate"
    ):
        raise ValueError(
            "make_stateful_loss_scaled_master_update_step does not support "
            "state_policy='optimizer_step_aggregate' with accumulation.steps > 1; "
            "use make_train_step instead."
        )
    step = _make_stateful_master_step(
        _plan_loss(plan, loss_fn),
        optimizer,
        state_policy=state_policy,
        has_aux=has_aux,
        model_state_aggregator=model_state_aggregator,
        helper="make_stateful_loss_scaled_master_update_step",
        pass_quantization_key=pass_quantization_key,
        manage_model_state=True,
    )

    def public_step(*args, **kwargs):
        *results, _ = step(*args, **kwargs)
        return tuple(results)

    return public_step


def _make_stateful_master_step(
    loss_fn: Callable[..., tuple[Any, Any | None]],
    optimizer: OptimizerBundle,
    *,
    state_policy: str,
    has_aux: bool,
    model_state_aggregator: ModelStateAggregator | None,
    helper: str,
    pass_quantization_key: bool = False,
    manage_model_state: bool = True,
    takes_frozen_arg: bool = False,
    observed_value_and_grad: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    """Build a stateful step with optional observations from the backward pass.

    The hook returns a transform with the same cotangents as
    ``jax.value_and_grad(..., has_aux=True)``, paired with observations.
    Both paths convert those cotangents to Euclidean gradients here.
    """
    _check_state_policy(state_policy, model_state_aggregator)
    _check_accumulation_guard(optimizer, helper)
    split_mode = optimizer.precision_config.master_params == "split"

    def scaled_stateful_loss(
        master,
        visible_template,
        model_state,
        forward_key,
        quantization_key,
        loss_scale,
        *args,
        **kwargs,
    ):
        visible = master if split_mode else _cast_tree_like(master, visible_template)
        call_kwargs = (
            {**kwargs, "quantization_key": quantization_key}
            if pass_quantization_key
            else kwargs
        )
        return _scale_stateful_loss_value(
            loss_fn(
                visible,
                _clone_model_state(model_state),
                forward_key,
                *args,
                **call_kwargs,
            ),
            loss_scale,
            has_aux=has_aux,
        )

    scaled_value_and_grad = (
        jax.value_and_grad(scaled_stateful_loss, has_aux=True)
        if observed_value_and_grad is None
        else observed_value_and_grad(scaled_stateful_loss)
    )

    def step(
        visible_params,
        master_params,
        opt_state,
        model_state,
        loss_scale_state,
        rng,
        *args,
        **kwargs,
    ):
        if pass_quantization_key and "quantization_key" in kwargs:
            raise TypeError(
                "got multiple values for keyword argument 'quantization_key' "
                "when pass_quantization_key=True."
            )
        frozen = args[0] if takes_frozen_arg else _UNSET
        precision = optimizer.precision_config
        master_params = _resolve_master_params(visible_params, master_params, precision)
        if loss_scale_state is None:
            loss_scale_state = init_loss_scale_state(precision)
        candidate_rng, forward_key = _next_forward_key(rng)
        candidate_rng, quant_key = _next_quantization_key(
            candidate_rng, enabled=pass_quantization_key
        )
        candidate_rng, sr_key = _next_rounding_key(candidate_rng, precision)
        scale = _current_loss_scale(loss_scale_state, precision)
        eval_params = (
            visible_params if (master_params is None or split_mode) else master_params
        )
        result = scaled_value_and_grad(
            eval_params,
            visible_params,
            model_state,
            forward_key,
            quant_key,
            scale,
            *args,
            **kwargs,
        )
        if observed_value_and_grad is not None:
            result, observations = result
        (_, (value, proposed_model_state)), cotangents = result
        # Observed steps vote on objective and gradient failures independently.
        # Only real gradient overflow may reduce the dynamic loss scale.
        loss = _primary_loss(value, has_aux=has_aux)
        grads, grads_finite = _unscale_gradients(
            optimizer,
            _euclidean_gradients(cotangents),
            scale,
            loss if observed_value_and_grad is None else None,
        )
        if observed_value_and_grad is not None:
            value = (value, observations)
        commit = _commit_update(
            optimizer,
            visible_params,
            master_params,
            opt_state,
            grads,
            grads_finite,
            sr_key=sr_key,
            frozen=frozen,
        )
        grad_committed = jnp.logical_and(grads_finite, commit.accepted)
        if manage_model_state:
            model_state, all_finite = _commit_single_step_model_state(
                state_policy,
                model_state,
                proposed_model_state,
                grad_committed,
                optimizer=optimizer,
                model_state_aggregator=model_state_aggregator,
            )
        else:
            all_finite = grad_committed
        rng = _commit_rng(
            rng,
            candidate_rng,
            committed=grad_committed,
            update_applied=commit.status.update_applied,
        )
        loss_scale_state = _updated_loss_scale_state(
            loss_scale_state,
            grads_finite=grads_finite,
            accepted=commit.accepted,
            precision=precision,
        )
        info = StatefulStepInfo(
            value=value,
            proposed_model_state=proposed_model_state,
            all_finite=all_finite,
            forward_key=forward_key,
            grads_finite=grads_finite,
            update_applied=commit.status.update_applied,
            quantization_key=quant_key,
        )
        return (
            commit.visible,
            commit.master,
            commit.opt_state,
            model_state,
            loss_scale_state,
            rng,
            info,
            commit.status,
        )

    return step


def make_train_step(
    loss_fn: Callable[..., tuple[Any, Any | None]],
    optimizer: OptimizerBundle,
    *,
    state_policy: Literal[
        "frozen",
        "microbatch_sequential",
        "optimizer_step_aggregate",
        "external",
    ] = "frozen",
    has_aux: bool = False,
    model_state_aggregator: ModelStateAggregator | None = None,
    pass_quantization_key: bool = False,
    freeze_model_state_after_steps: int | None = None,
) -> Callable[..., Any]:
    """Return a step over visible params plus ``TrainState``.

    The step honors the bundle's precision policy: master parameters, loss
    scaling, and stochastic parameter rounding. With ``accumulation.steps > 1``
    each call is one microbatch and the optimizer state owns the window; a
    nonfinite microbatch discards its window. ``counters`` and
    ``info.update_applied`` follow applied updates. ``TrainState`` is a
    PyTree, so the step runs under ``jax.jit`` and ``jax.lax.scan``.

    Call ``step(params, state, plan.frozen, *loss_args)``. The step combines
    the complementary parameter trees before calling the loss. Pass the
    frozen tree through the outermost JIT and exclude it from donation.
    """

    inner_step = _make_stateful_master_step(
        _partitioned_loss(loss_fn),
        optimizer,
        state_policy=state_policy,
        has_aux=has_aux,
        model_state_aggregator=model_state_aggregator,
        helper="make_train_step",
        pass_quantization_key=pass_quantization_key,
        manage_model_state=False,
        takes_frozen_arg=True,
    )

    return _composite_step(
        inner_step,
        optimizer,
        state_policy=state_policy,
        model_state_aggregator=model_state_aggregator,
        freeze_model_state_after_steps=freeze_model_state_after_steps,
    )


def _composite_step(
    inner_step: Callable[..., Any],
    optimizer: OptimizerBundle,
    *,
    state_policy: str,
    model_state_aggregator: ModelStateAggregator | None,
    freeze_model_state_after_steps: int | None,
) -> Callable[..., Any]:
    freeze_after = _validate_freeze_model_state_after_steps(
        freeze_model_state_after_steps
    )

    def step(visible_params, step_state: TrainState, frozen, *args, **kwargs):
        _check_step_state_masters(visible_params, step_state, optimizer)
        (
            visible_params,
            master_params,
            opt_state,
            _,
            loss_scale_state,
            rng,
            info,
            status,
        ) = inner_step(
            visible_params,
            step_state.master_params,
            step_state.optimizer_state,
            step_state.model_state,
            step_state.loss_scale,
            step_state.rng,
            frozen,
            *args,
            **kwargs,
        )
        step_state, combined_all_finite = _commit_model_state_and_advance(
            step_state,
            optimizer,
            state_policy=state_policy,
            model_state_aggregator=model_state_aggregator,
            freeze_model_state_after_steps=freeze_after,
            status=status,
            grad_committed=info.all_finite,
            proposed_model_state=info.proposed_model_state,
            optimizer_state=opt_state,
            master_params=master_params,
            loss_scale=loss_scale_state,
            rng=rng,
        )
        info = info._replace(all_finite=combined_all_finite)
        return visible_params, step_state, info

    return step


def make_skip_attempt_step(
    optimizer: OptimizerBundle,
) -> Callable[[TrainState], TrainState]:
    """Return a step that records an attempt without applying an update.

    Use it for a batch that carries no supervision: the step computes no loss
    or gradient. Parameters, optimizer moments and bias-correction counts,
    model state, loss scale, and RNG streams are unchanged.
    ``counters.microstep`` and ``counters.attempted_update`` advance;
    ``counters.successful_update`` does not. Under
    ``ScheduleConfig(step_counter="attempt")`` the skipped attempt consumes its
    schedule slot, so the next applied update uses the next slot's learning
    rate; under ``"optimizer"`` the schedule does not move. The step runs
    under ``jax.jit``.
    """

    if optimizer.accumulation_config.steps > 1:
        raise NotImplementedError(
            "make_skip_attempt_step requires accumulation steps=1; with "
            "accumulation an attempt is a whole optimizer window."
        )
    attempt_clock = optimizer.schedule_config.step_counter == "attempt"

    def step(step_state: TrainState) -> TrainState:
        skipped = UpdateStatus(
            accumulating=jnp.asarray(False),
            update_applied=jnp.asarray(False),
            window_discarded=jnp.asarray(True),
            microsteps_in_window=jnp.asarray(0, dtype=jnp.int32),
        )
        optimizer_state = step_state.optimizer_state
        if attempt_clock:
            optimizer_state = _advance_schedule_clocks(optimizer_state, 1)
        return replace(
            step_state,
            optimizer_state=optimizer_state,
            counters=_advance_step_counters(
                step_state.counters,
                status=skipped,
                committed=False,
                schedule_counter=optimizer.schedule_config.step_counter,
                dynamic_loss_scale=optimizer.precision_config.loss_scale == "dynamic",
            ),
        )

    return step


def make_plan_loss_scaled_master_update_step(
    plan: CombinableTrainingPlanProtocol,
    loss_fn: Callable[..., Any],
    optimizer: OptimizerBundle,
    *,
    has_aux: bool = False,
) -> Callable[..., Any]:
    """Return a loss-scaled master step whose loss receives ``plan.combine``."""

    _require_unary_projection(optimizer, "make_plan_loss_scaled_master_update_step")
    return make_loss_scaled_master_update_step(
        _plan_loss(plan, loss_fn),
        optimizer,
        has_aux=has_aux,
    )


def make_plan_master_update_step(
    plan: CombinableTrainingPlanProtocol,
    loss_fn: Callable[..., Any],
    optimizer: OptimizerBundle,
    *,
    has_aux: bool = False,
) -> Callable[..., Any]:
    """Return a master-parameter step whose loss receives ``plan.combine``."""

    _require_unary_projection(optimizer, "make_plan_master_update_step")
    return make_master_update_step(
        _plan_loss(plan, loss_fn), optimizer, has_aux=has_aux
    )


def make_loss_bundle_update_step(
    loss_fn: Callable[..., LossBundle],
    optimizer: OptimizerBundle,
    *,
    microbatch_axis: int | None = None,
    microbatch_count: int | None = None,
) -> Callable[..., Any]:
    """Return an update step for exact summed-loss/normalizer contracts.

    Microbatch sums accumulate in the bundle's accumulation dtype. Updates apply
    directly to the supplied parameters with round-to-nearest.
    """

    _require_unary_projection(optimizer, "make_loss_bundle_update_step")
    _check_direct_precision(optimizer, "make_loss_bundle_update_step")
    return _direct_loss_bundle_step(
        loss_fn,
        optimizer,
        microbatch_axis=microbatch_axis,
        microbatch_count=microbatch_count,
    )


def _require_single_step_optimizer(optimizer: OptimizerBundle) -> None:
    if optimizer.accumulation_config.steps != 1:
        raise ValueError(
            "LossBundle requires an optimizer compiled with accumulation steps=1. "
            "Use make_accumulating_loss_bundle_update_step to accumulate sums "
            "and normalizers across calls."
        )


def _direct_loss_bundle_step(
    loss_fn: Callable[..., LossBundle],
    optimizer: OptimizerBundle,
    *,
    microbatch_axis: int | None,
    microbatch_count: int | None,
) -> Callable[..., Any]:
    _require_single_step_optimizer(optimizer)
    _validate_microbatches(microbatch_axis, microbatch_count)
    value_and_grad = _value_and_grad(_loss_bundle_sum, has_aux=True)

    def step(trainable, opt_state, *args, **kwargs):
        bundle, grads = _evaluate_loss_bundle_value_and_grad(
            value_and_grad,
            loss_fn,
            trainable,
            args,
            kwargs,
            microbatch_axis=microbatch_axis,
            microbatch_count=microbatch_count,
            accumulate_dtype=optimizer.accumulation_config.accumulate_dtype,
        )
        grads = _tree_divide(grads, bundle.normalizer)
        normalized = _normalized_loss_bundle(bundle)
        if optimizer.gradient_policy.nonfinite == "skip":
            loss = jnp.where(
                jnp.asarray(bundle.normalizer) > 0, normalized.loss_sum, jnp.nan
            )
            grads = _guard_objective(optimizer, grads, (loss, bundle.normalizer))
        commit = _commit_update(optimizer, trainable, None, opt_state, grads)
        return commit.visible, commit.opt_state, normalized

    return step


def make_accumulating_loss_bundle_update_step(
    loss_fn: Callable[..., LossBundle],
    optimizer: OptimizerBundle,
    *,
    accumulation: AccumulationConfig,
    model_state_aggregator: ModelStateAggregator | None = None,
) -> Callable[..., Any]:
    """Return a stateful exact numerator/normalizer accumulation step.

    Updates apply directly to the supplied parameters with round-to-nearest.
    """

    _require_unary_projection(optimizer, "make_accumulating_loss_bundle_update_step")
    _check_direct_precision(optimizer, "make_accumulating_loss_bundle_update_step")
    _require_single_step_optimizer(optimizer)
    if accumulation.steps <= 1:
        raise ValueError("stateful accumulation requires accumulation.steps > 1.")
    if (
        isinstance(model_state_aggregator, _LeafStateAggregator)
        and model_state_aggregator.has_non_replace_step_update
    ):
        raise ValueError(
            "make_accumulating_loss_bundle_update_step only supports leaf state "
            "aggregators whose step_update is 'replace'; use "
            "make_train_step for inter-step reductions."
        )
    value_and_grad = _value_and_grad(_loss_bundle_sum, has_aux=True)

    def step(trainable, opt_state, accumulation_state, *args, **kwargs):
        config = accumulation_state.config
        if config is None or config.to_dict() != accumulation.to_dict():
            raise ValueError("External accumulation config does not match the step.")
        (_, bundle), grads = value_and_grad(trainable, loss_fn, args, kwargs)
        grads = _cast_gradient_tree(grads, accumulation.accumulate_dtype)
        all_finite = _tree_all_finite(
            (bundle.loss_sum, bundle.normalizer, grads, bundle.new_model_state)
        )
        safe_grads = _zero_unless(all_finite, grads)
        next_accumulation = _accumulate_loss_bundle_state(
            accumulation_state,
            bundle,
            safe_grads,
            accumulation=accumulation,
            all_finite=all_finite,
            accumulate_dtype=accumulation.accumulate_dtype,
            model_state_aggregator=model_state_aggregator,
            exclude_mask=optimizer.flora_exclude_mask,
        )
        accumulated_bundle = _loss_bundle_from_accumulation(next_accumulation)
        if (
            isinstance(model_state_aggregator, _LeafStateAggregator)
            and bundle.new_model_state is not None
        ):
            accumulated_bundle = replace(
                accumulated_bundle,
                new_model_state=_cast_tree_like(
                    accumulated_bundle.new_model_state, bundle.new_model_state
                ),
            )
        normalized = _normalized_loss_bundle(accumulated_bundle)
        boundary = next_accumulation.microsteps_in_window >= accumulation.steps
        window_finite = jnp.logical_and(
            next_accumulation.all_finite,
            _tree_all_finite(
                (
                    next_accumulation.grad_numerator,
                    normalized.loss_sum,
                    normalized.new_model_state,
                    next_accumulation.normalizer,
                )
            ),
        )
        window_finite = jnp.logical_and(window_finite, next_accumulation.normalizer > 0)
        # Every partition must take the same decision; a partition that skips
        # would leave the others waiting in the optimizer's collectives.
        window_finite = _agree_across_axes(window_finite, optimizer)
        attempt_update = jnp.logical_and(boundary, window_finite)

        def apply_accumulated_update(operand):
            weights, state, _ = operand
            numerator = next_accumulation.grad_numerator
            if accumulation.flora_rank is not None:
                numerator = flora.reconstruct(numerator, weights)
            averaged_grads = _tree_divide(numerator, next_accumulation.normalizer)
            commit = _commit_update(
                optimizer,
                weights,
                None,
                state,
                averaged_grads,
                _tree_all_finite(averaged_grads),
                sr_key=None,
            )
            return commit.visible, commit.opt_state, commit.status.update_applied

        # Reconstruct sketches and run the optimizer only at finite boundaries.
        trainable, opt_state, update_applied = _run_if(
            attempt_update,
            apply_accumulated_update,
            (trainable, opt_state, jnp.asarray(False)),
        )
        if optimizer.schedule_config.step_counter == "attempt":
            # An empty or nonfinite window never reaches the optimizer but
            # still consumes its schedule slot.
            opt_state = _advance_schedule_clocks(
                opt_state, jnp.logical_and(boundary, jnp.logical_not(attempt_update))
            )
        accumulation_state = _reset_completed_window(next_accumulation, boundary)
        info = AccumulatingLossBundleInfo(
            loss_bundle=normalized,
            update_applied=update_applied,
            all_finite=jnp.where(
                boundary,
                jnp.logical_and(window_finite, update_applied),
                next_accumulation.all_finite,
            ),
        )
        return trainable, opt_state, accumulation_state, info

    return step


def make_plan_loss_bundle_update_step(
    plan: CombinableTrainingPlanProtocol,
    loss_fn: Callable[..., LossBundle],
    optimizer: OptimizerBundle,
    *,
    microbatch_axis: int | None = None,
    microbatch_count: int | None = None,
) -> Callable[..., Any]:
    """Return a ``LossBundle`` update step whose loss receives ``plan.combine``."""

    _require_unary_projection(optimizer, "make_plan_loss_bundle_update_step")
    _check_direct_precision(optimizer, "make_plan_loss_bundle_update_step")

    return _direct_loss_bundle_step(
        _plan_loss(plan, loss_fn),
        optimizer,
        microbatch_axis=microbatch_axis,
        microbatch_count=microbatch_count,
    )


def make_sam_step(
    *,
    plan: CombinableTrainingPlanProtocol,
    base_optimizer: OptimizerBundle,
    config: SAMConfig | ASAMConfig | None = None,
    adaptive_mask: Any | None = None,
    loss_fn: Callable[..., Any],
    has_aux: bool = False,
    microbatch_axis: int | None = None,
    microbatch_count: int | None = None,
    microbatch_reduction: Literal["mean", "sum"] = "mean",
) -> Callable[..., Any]:
    """Return a functional two-pass SAM/ASAM update step.

    The base optimizer is applied to gradients from perturbed parameters, but
    the returned trainable tree descends from the original unperturbed params.
    Both passes evaluate the model at the trainable dtype, and microbatch sums
    accumulate in the bundle's accumulation dtype. Updates apply directly to
    the supplied parameters with round-to-nearest.
    """

    _require_unary_projection(base_optimizer, "make_sam_step")
    _check_direct_precision(base_optimizer, "make_sam_step")
    config = SAMConfig() if config is None else config
    adaptive = isinstance(config, ASAMConfig)
    eta = config.eta if adaptive else 0.0
    if base_optimizer.accumulation_config.steps != 1:
        raise ValueError(
            "SAM/ASAM steps require a base optimizer with accumulation_steps=1; "
            "use microbatch_axis on make_sam_step for exact SAM accumulation."
        )
    _validate_microbatches(microbatch_axis, microbatch_count)
    if microbatch_reduction not in {"mean", "sum"}:
        raise ValueError("microbatch_reduction must be 'mean' or 'sum'.")
    mask = _sam_perturb_mask(plan, config)
    accumulate_dtype = base_optimizer.accumulation_config.accumulate_dtype
    value_and_grad = _value_and_grad(
        _plan_loss(plan, loss_fn),
        has_aux=has_aux,
    )

    def step(trainable, opt_state, *args, **kwargs):
        value, grads = _evaluate_sam_value_and_grad(
            value_and_grad,
            trainable,
            args,
            kwargs,
            microbatch_axis=microbatch_axis,
            microbatch_count=microbatch_count,
            microbatch_reduction=microbatch_reduction,
            accumulate_dtype=accumulate_dtype,
        )
        loss, aux = _split_value_aux(value, has_aux=has_aux)
        perturbation, perturbation_norm = sam_perturbation(
            grads,
            params=trainable,
            rho=config.rho,
            adaptive=adaptive,
            eta=eta,
            eps=config.eps,
            mask=mask,
            adaptive_mask=adaptive_mask,
            axis_name=config.axis_name,
            partition_axis_names=config.partition_axis_names,
            replicated_axis_names=config.replicated_axis_names,
        )
        perturbed = _cast_tree_like(
            add_perturbation(trainable, perturbation), trainable
        )
        perturbed_value, perturbed_grads = _evaluate_sam_value_and_grad(
            value_and_grad,
            perturbed,
            args,
            kwargs,
            microbatch_axis=microbatch_axis,
            microbatch_count=microbatch_count,
            microbatch_reduction=microbatch_reduction,
            accumulate_dtype=accumulate_dtype,
        )
        perturbed_loss, perturbed_aux = _split_value_aux(
            perturbed_value,
            has_aux=has_aux,
        )
        perturbed_grads = _guard_objective(
            base_optimizer, perturbed_grads, (loss, perturbed_loss)
        )
        commit = _commit_update(
            base_optimizer, trainable, None, opt_state, perturbed_grads
        )
        info = SAMStepInfo(
            loss=loss,
            perturbed_loss=perturbed_loss,
            aux=aux,
            perturbed_aux=perturbed_aux,
            grad_norm=global_l2_norm(
                grads,
                axis_name=config.axis_name,
                partition_axis_names=config.partition_axis_names,
                replicated_axis_names=config.replicated_axis_names,
            ),
            perturbation_norm=perturbation_norm,
        )
        return commit.visible, commit.opt_state, info

    return step


def make_stateful_sam_step(
    *,
    plan: CombinableTrainingPlanProtocol,
    base_optimizer: OptimizerBundle,
    config: SAMConfig | ASAMConfig | None = None,
    adaptive_mask: Any | None = None,
    loss_fn: Callable[..., tuple[Any, Any | None]],
    state_policy: Literal[
        "frozen",
        "microbatch_sequential",
        "optimizer_step_aggregate",
        "external",
    ] = "microbatch_sequential",
    has_aux: bool = False,
    model_state_aggregator: ModelStateAggregator | None = None,
    pass_quantization_key: bool = False,
) -> Callable[..., Any]:
    """Return a state/RNG-aware SAM/ASAM update step.

    The same SAM PRNG key is replayed for both passes. Model-state updates from
    the first pass are committed only after a finite successful update; second
    pass state updates are always discarded. Updates apply directly to the
    supplied parameters, with ``parameter_rounding="stochastic"`` drawing keys
    from ``rng.stochastic_rounding``. Use ``make_sam_train_step`` for master
    parameters and loss scaling.
    """

    _require_unary_projection(base_optimizer, "make_stateful_sam_step")
    _check_direct_precision(
        base_optimizer, "make_stateful_sam_step", allows_stochastic_rounding=True
    )
    core = _make_sam_core(
        plan=plan,
        base_optimizer=base_optimizer,
        config=config,
        adaptive_mask=adaptive_mask,
        loss_fn=_plan_loss(plan, loss_fn),
        state_policy=state_policy,
        has_aux=has_aux,
        model_state_aggregator=model_state_aggregator,
        master_aware=False,
        pass_quantization_key=pass_quantization_key,
        manage_model_state=True,
    )

    def step(trainable, opt_state, model_state, rng, *args, **kwargs):
        trainable, _, opt_state, model_state, _, rng, info, _ = core(
            trainable, None, opt_state, model_state, None, rng, *args, **kwargs
        )
        return trainable, opt_state, model_state, rng, info

    return step


def make_sam_train_step(
    *,
    plan: TrainingPlanProtocol,
    base_optimizer: OptimizerBundle,
    config: SAMConfig | ASAMConfig | None = None,
    adaptive_mask: Any | None = None,
    loss_fn: Callable[..., tuple[Any, Any | None]],
    state_policy: Literal[
        "frozen",
        "microbatch_sequential",
        "optimizer_step_aggregate",
        "external",
    ] = "microbatch_sequential",
    has_aux: bool = False,
    model_state_aggregator: ModelStateAggregator | None = None,
    pass_quantization_key: bool = False,
    freeze_model_state_after_steps: int | None = None,
) -> Callable[..., Any]:
    """Return a SAM/ASAM step over visible params plus ``TrainState``.

    The step honors the bundle's precision policy like
    ``make_train_step``. The perturbation is computed from and added
    to the optimization parameters (masters when present); both passes evaluate
    the model at the visible dtype and share one loss scale. A nonfinite pass
    rejects the update and lowers a dynamic loss scale.

    Call ``step(params, state, plan.frozen, *loss_args)``. The step combines
    the complementary parameter trees before calling the loss. Pass the
    frozen tree through the outermost JIT and exclude it from donation.
    """

    core = _make_sam_core(
        plan=plan,
        base_optimizer=base_optimizer,
        config=config,
        adaptive_mask=adaptive_mask,
        loss_fn=_partitioned_loss(loss_fn),
        state_policy=state_policy,
        has_aux=has_aux,
        model_state_aggregator=model_state_aggregator,
        master_aware=True,
        pass_quantization_key=pass_quantization_key,
        manage_model_state=False,
        takes_frozen_arg=True,
    )

    return _composite_step(
        core,
        base_optimizer,
        state_policy=state_policy,
        model_state_aggregator=model_state_aggregator,
        freeze_model_state_after_steps=freeze_model_state_after_steps,
    )


def _make_sam_core(
    *,
    plan: TrainingPlanProtocol,
    base_optimizer: OptimizerBundle,
    config: SAMConfig | ASAMConfig | None,
    adaptive_mask: Any | None = None,
    loss_fn: Callable[..., tuple[Any, Any | None]],
    state_policy: str,
    has_aux: bool,
    model_state_aggregator: ModelStateAggregator | None,
    master_aware: bool,
    pass_quantization_key: bool = False,
    manage_model_state: bool = True,
    takes_frozen_arg: bool = False,
) -> Callable[..., Any]:
    config = SAMConfig() if config is None else config
    _check_state_policy(state_policy, model_state_aggregator)
    adaptive = isinstance(config, ASAMConfig)
    eta = config.eta if adaptive else 0.0
    if base_optimizer.accumulation_config.steps != 1:
        raise ValueError(
            "stateful SAM/ASAM steps require a base optimizer with accumulation_steps=1."
        )
    mask = _sam_perturb_mask(plan, config)
    precision = base_optimizer.precision_config
    split_mode = master_aware and precision.master_params == "split"

    def stateful_loss(
        params,
        visible_template,
        model_state,
        sam_key,
        quantization_key,
        scale,
        *args,
        **kwargs,
    ):
        call_kwargs = (
            {**kwargs, "quantization_key": quantization_key}
            if pass_quantization_key
            else kwargs
        )
        eval_visible = (
            params if split_mode else _cast_tree_like(params, visible_template)
        )
        return _scale_stateful_loss_value(
            loss_fn(
                eval_visible,
                _clone_model_state(model_state),
                sam_key,
                *args,
                **call_kwargs,
            ),
            scale,
            has_aux=has_aux,
        )

    value_and_grad = _value_and_grad(stateful_loss, has_aux=True)

    def step(
        visible_params,
        master_params,
        opt_state,
        model_state,
        loss_scale_state,
        rng,
        *args,
        **kwargs,
    ):
        if pass_quantization_key and "quantization_key" in kwargs:
            raise TypeError(
                "got multiple values for keyword argument 'quantization_key' "
                "when pass_quantization_key=True."
            )
        frozen = args[0] if takes_frozen_arg else _UNSET
        if master_aware:
            master_params = _resolve_master_params(
                visible_params, master_params, precision
            )
            if loss_scale_state is None:
                loss_scale_state = init_loss_scale_state(precision)
        if split_mode:
            _validate_split_optimizer_state(opt_state, caller="make_sam_train_step")
        scale = (
            _current_loss_scale(loss_scale_state, precision)
            if master_aware
            else jnp.asarray(1.0, dtype=jnp.float32)
        )

        def gradients(scaled_grads, loss):
            if master_aware:
                return _unscale_gradients(base_optimizer, scaled_grads, scale, loss)
            finite = _tree_all_finite((loss, scaled_grads))
            return scaled_grads, _agree_across_axes(finite, base_optimizer)

        params = (
            visible_params if (master_params is None or split_mode) else master_params
        )
        candidate_rng, sam_key = _next_sam_key(rng)
        candidate_rng, quant_key = _next_quantization_key(
            candidate_rng, enabled=pass_quantization_key
        )
        candidate_rng, sr_key = _next_rounding_key(candidate_rng, precision)
        (_, (value, proposed_model_state)), scaled_grads = value_and_grad(
            params,
            visible_params,
            model_state,
            sam_key,
            quant_key,
            scale,
            *args,
            **kwargs,
        )
        loss, aux = _split_value_aux(value, has_aux=has_aux)
        grads, first_finite = gradients(scaled_grads, loss)
        safe_grads = _zero_unless(first_finite, grads)
        perturbation, perturbation_norm = sam_perturbation(
            safe_grads,
            params=params,
            rho=config.rho,
            adaptive=adaptive,
            eta=eta,
            eps=config.eps,
            mask=mask,
            adaptive_mask=adaptive_mask,
            axis_name=config.axis_name,
            partition_axis_names=config.partition_axis_names,
            replicated_axis_names=config.replicated_axis_names,
        )
        perturbed = add_perturbation(params, perturbation)
        if split_mode:
            perturbed = _cast_tree_like(perturbed, visible_params)
        (_, (perturbed_value, perturbed_model_state)), scaled_perturbed_grads = (
            value_and_grad(
                perturbed,
                visible_params,
                model_state,
                sam_key,
                quant_key,
                scale,
                *args,
                **kwargs,
            )
        )
        perturbed_loss, perturbed_aux = _split_value_aux(
            perturbed_value,
            has_aux=has_aux,
        )
        perturbed_grads, second_finite = gradients(
            scaled_perturbed_grads, perturbed_loss
        )
        grads_finite = jnp.logical_and(first_finite, second_finite)
        commit = _commit_update(
            base_optimizer,
            visible_params,
            master_params,
            opt_state,
            perturbed_grads,
            grads_finite,
            sr_key=sr_key,
            frozen=frozen,
        )
        grad_committed = jnp.logical_and(grads_finite, commit.accepted)
        if manage_model_state:
            model_state, all_finite = _commit_single_step_model_state(
                state_policy,
                model_state,
                proposed_model_state,
                grad_committed,
                optimizer=base_optimizer,
                model_state_aggregator=model_state_aggregator,
            )
        else:
            all_finite = grad_committed
        rng = _commit_rng(
            rng,
            candidate_rng,
            committed=grad_committed,
            update_applied=commit.status.update_applied,
        )
        if master_aware:
            loss_scale_state = _updated_loss_scale_state(
                loss_scale_state,
                grads_finite=grads_finite,
                accepted=commit.accepted,
                precision=precision,
            )
        info = StatefulSAMStepInfo(
            loss=loss,
            perturbed_loss=perturbed_loss,
            aux=aux,
            perturbed_aux=perturbed_aux,
            proposed_model_state=proposed_model_state,
            perturbed_model_state=perturbed_model_state,
            grad_norm=global_l2_norm(
                safe_grads,
                axis_name=config.axis_name,
                partition_axis_names=config.partition_axis_names,
                replicated_axis_names=config.replicated_axis_names,
            ),
            perturbation_norm=perturbation_norm,
            all_finite=all_finite,
            failed_pass=jnp.where(
                first_finite,
                jnp.where(second_finite, 0, 2),
                1,
            ),
            sam_key=sam_key,
            update_applied=commit.status.update_applied,
            quantization_key=quant_key,
        )
        return (
            commit.visible,
            commit.master,
            commit.opt_state,
            model_state,
            loss_scale_state,
            rng,
            info,
            commit.status,
        )

    return step


def _evaluate_sam_value_and_grad(
    value_and_grad: Callable[..., Any],
    trainable: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    microbatch_axis: int | None,
    microbatch_count: int | None,
    microbatch_reduction: Literal["mean", "sum"],
    accumulate_dtype: Any,
) -> tuple[Any, Any]:
    if microbatch_axis is None:
        return value_and_grad(trainable, *args, **kwargs)

    def evaluate(micro_args, micro_kwargs):
        return _promote_accumulator_tree(
            value_and_grad(trainable, *micro_args, **micro_kwargs),
            accumulate_dtype,
        )

    return _reduce_microbatches(
        evaluate,
        _tree_add,
        args,
        kwargs,
        axis=microbatch_axis,
        count=microbatch_count,
        mean=microbatch_reduction == "mean",
    )


def _loss_bundle_sum(
    trainable: Any,
    loss_fn: Callable[..., LossBundle],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, LossBundle]:
    bundle = loss_fn(trainable, *args, **kwargs)
    if not isinstance(bundle, LossBundle):
        raise TypeError("loss_fn must return a LossBundle.")
    return bundle.loss_sum, _map_loss_totals(bundle, jax.lax.stop_gradient)


def _evaluate_loss_bundle_value_and_grad(
    value_and_grad: Callable[..., Any],
    loss_fn: Callable[..., LossBundle],
    trainable: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    microbatch_axis: int | None,
    microbatch_count: int | None,
    accumulate_dtype: Any,
) -> tuple[LossBundle, Any]:
    def evaluate(micro_args, micro_kwargs):
        (_, bundle), grads = value_and_grad(
            trainable, loss_fn, micro_args, micro_kwargs
        )
        return (
            _promote_loss_bundle(bundle, accumulate_dtype),
            _promote_accumulator_tree(grads, accumulate_dtype),
        )

    if microbatch_axis is None:
        return evaluate(args, kwargs)
    return _reduce_microbatches(
        evaluate,
        _add_loss_bundles,
        args,
        kwargs,
        axis=microbatch_axis,
        count=microbatch_count,
    )


def _add_loss_bundles(left: LossBundle, right: LossBundle) -> LossBundle:
    return LossBundle(
        loss_sum=left.loss_sum + right.loss_sum,
        normalizer=left.normalizer + right.normalizer,
        metrics_sums=_add_mappings(left.metrics_sums, right.metrics_sums),
        metric_normalizers=_add_mappings(
            left.metric_normalizers,
            right.metric_normalizers,
        ),
        new_model_state=right.new_model_state,
        aux_sums=_add_mappings(left.aux_sums, right.aux_sums),
        aux_normalizers=_add_mappings(left.aux_normalizers, right.aux_normalizers),
    )


def _accumulate_loss_bundle_state(
    state: AccumulationState,
    bundle: LossBundle,
    grads: Any,
    *,
    all_finite: Any,
    accumulation: AccumulationConfig,
    accumulate_dtype: Any,
    model_state_aggregator: ModelStateAggregator | None = None,
    exclude_mask: Any | None = None,
) -> AccumulationState:
    bundle = _promote_loss_bundle(bundle, accumulate_dtype)
    next_microsteps = state.microsteps_in_window + jnp.asarray(1, dtype=jnp.int32)
    return replace(
        state,
        grad_numerator=flora.accumulate(
            state.grad_numerator, grads, exclude_mask=exclude_mask
        )
        if accumulation.flora_rank is not None
        else _tree_add(state.grad_numerator, grads),
        loss_sum=state.loss_sum + bundle.loss_sum,
        normalizer=state.normalizer + bundle.normalizer,
        metric_sums=_add_mappings(state.metric_sums, bundle.metrics_sums),
        metric_normalizers=_add_mappings(
            state.metric_normalizers,
            bundle.metric_normalizers,
        ),
        aux_sums=_add_mappings(state.aux_sums, bundle.aux_sums),
        aux_normalizers=_add_mappings(
            state.aux_normalizers,
            bundle.aux_normalizers,
        ),
        microsteps_in_window=next_microsteps,
        all_finite=jnp.logical_and(state.all_finite, all_finite),
        pending_model_state=_merge_pending_model_state(
            state.pending_model_state,
            bundle.new_model_state,
            model_state_aggregator,
            current_state_valid=state.pending_model_state_valid,
            window_count=next_microsteps,
        ),
        pending_model_state_valid=(
            state.pending_model_state_valid
            if bundle.new_model_state is None
            else jnp.asarray(True)
        ),
    )


def _loss_bundle_from_accumulation(state: AccumulationState) -> LossBundle:
    return LossBundle(
        loss_sum=state.loss_sum,
        normalizer=state.normalizer,
        metrics_sums=state.metric_sums,
        metric_normalizers=state.metric_normalizers,
        new_model_state=state.pending_model_state,
        aux_sums=state.aux_sums,
        aux_normalizers=state.aux_normalizers,
    )


def _merge_pending_model_state(
    current_state: Any | None,
    new_state: Any | None,
    model_state_aggregator: ModelStateAggregator | None,
    *,
    current_state_valid: Any,
    window_count: Any,
) -> Any | None:
    if model_state_aggregator is None:
        return new_state
    if new_state is None:
        return current_state
    if current_state is None:
        if isinstance(model_state_aggregator, _LeafStateAggregator):
            return model_state_aggregator.seed_window(new_state, new_state)
        return new_state
    if isinstance(model_state_aggregator, _LeafStateAggregator):
        merged_state = model_state_aggregator.reduce_window(
            current_state, new_state, window_count
        )
        seeded_state = jax.tree.map(
            lambda seeded, ref: (
                None if seeded is None else with_reference_sharding(seeded, ref)
            ),
            model_state_aggregator.seed_window(new_state, new_state),
            current_state,
            is_leaf=lambda x: x is None,
        )
        return _select_tree(current_state_valid, merged_state, seeded_state)
    merged_state = model_state_aggregator(current_state, new_state)
    return _select_tree(current_state_valid, merged_state, new_state)


def _reset_completed_window(
    state: AccumulationState, boundary: Any
) -> AccumulationState:
    """Reset the live shapes and dtypes, including learned metric keys."""
    ongoing = jnp.logical_not(boundary)
    numerator = state.grad_numerator
    if isinstance(numerator, flora.FloraBuffer):
        numerator = _select_tree(boundary, flora.next_window(numerator), numerator)
    else:
        numerator = _zero_unless(ongoing, numerator)
    return replace(
        state,
        grad_numerator=numerator,
        loss_sum=_zero_unless(ongoing, state.loss_sum),
        normalizer=_zero_unless(ongoing, state.normalizer),
        metric_sums=_zero_unless(ongoing, state.metric_sums),
        metric_normalizers=_zero_unless(ongoing, state.metric_normalizers),
        aux_sums=_zero_unless(ongoing, state.aux_sums),
        aux_normalizers=_zero_unless(ongoing, state.aux_normalizers),
        microsteps_in_window=jnp.where(boundary, 0, state.microsteps_in_window),
        all_finite=boundary | state.all_finite,
        pending_model_state_valid=ongoing & state.pending_model_state_valid,
    )


def _normalized_loss_bundle(bundle: LossBundle) -> LossBundle:
    return LossBundle(
        loss_sum=bundle.loss_sum / bundle.normalizer,
        normalizer=jnp.asarray(1, dtype=jnp.asarray(bundle.normalizer).dtype),
        metrics_sums={
            key: value / bundle.metric_normalizers[key]
            for key, value in bundle.metrics_sums.items()
        },
        metric_normalizers={
            key: jnp.asarray(1, dtype=jnp.asarray(value).dtype)
            for key, value in bundle.metric_normalizers.items()
        },
        new_model_state=bundle.new_model_state,
        aux_sums={
            key: value / bundle.aux_normalizers[key]
            for key, value in bundle.aux_sums.items()
        },
        aux_normalizers={
            key: jnp.asarray(1, dtype=jnp.asarray(value).dtype)
            for key, value in bundle.aux_normalizers.items()
        },
    )


def _map_loss_totals(bundle: LossBundle, fn: Callable[[Any], Any]) -> LossBundle:
    """Map numeric totals without touching the model state or its gradients."""
    return replace(
        jax.tree.map(fn, replace(bundle, new_model_state=None)),
        new_model_state=bundle.new_model_state,
    )


def _add_mappings(
    left: dict[str, Any] | Any,
    right: dict[str, Any] | Any,
) -> dict[str, Any]:
    keys = set(left) | set(right)
    return {key: left.get(key, 0) + right.get(key, 0) for key in keys}


def _validate_microbatches(axis: int | None, count: int | None) -> None:
    if axis is not None and (
        not isinstance(axis, Integral) or isinstance(axis, bool) or axis < 0
    ):
        raise ValueError("microbatch_axis must be a non-negative integer.")
    if count is not None and (
        not isinstance(count, Integral) or isinstance(count, bool) or count <= 0
    ):
        raise ValueError("microbatch_count must be a positive integer.")
    if count is not None and axis is None:
        raise ValueError("microbatch_count requires microbatch_axis.")


def _resolve_microbatch_count(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    axis: int,
    count: int | None,
) -> int:
    if count is not None:
        return count
    sizes = {
        int(leaf.shape[axis])
        for leaf in jax.tree.leaves((args, kwargs), is_leaf=lambda x: x is None)
        if leaf is not None and hasattr(leaf, "shape") and len(leaf.shape) > axis
    }
    if not sizes:
        raise ValueError(
            "microbatch_axis was provided but no array argument has that axis; "
            "pass microbatch_count for broadcast-only arguments."
        )
    if len(sizes) != 1:
        raise ValueError(
            "microbatch_axis inferred inconsistent leading sizes; pass "
            "microbatch_count to broadcast non-microbatched arrays explicitly."
        )
    return sizes.pop()


def _reduce_microbatches(
    evaluate: Callable[..., tuple[Any, Any]],
    add_values: Callable[[Any, Any], Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    axis: int,
    count: int | None,
    mean: bool = False,
) -> tuple[Any, Any]:
    """Sum values and gradients in input order without unrolling the batch."""
    count = _resolve_microbatch_count(args, kwargs, axis=axis, count=count)
    if count <= 0:
        raise ValueError("microbatch_count must be positive.")

    def sample(index):
        def slice_leaf(leaf):
            shape = getattr(leaf, "shape", ())
            if len(shape) <= axis or shape[axis] != count:
                return leaf
            return jax.lax.dynamic_index_in_dim(
                leaf, index, axis, keepdims=False, allow_negative_indices=False
            )

        micro_args, micro_kwargs = jax.tree.map(slice_leaf, (args, kwargs))
        return evaluate(micro_args, micro_kwargs)

    def accumulate(carry, index):
        value, grads = sample(index)
        return (add_values(carry[0], value), _tree_add(carry[1], grads)), None

    totals = sample(0)
    if count > 1:
        totals, _ = jax.lax.scan(accumulate, totals, jnp.arange(1, count))
    return _tree_scale(totals, 1.0 / count) if mean else totals


def _tree_add(left: Any, right: Any) -> Any:
    return jax.tree.map(
        lambda lhs, rhs: None if lhs is None else lhs + rhs,
        left,
        right,
        is_leaf=lambda x: x is None,
    )


def _tree_scale(tree: Any, scale: float) -> Any:
    return jax.tree.map(
        lambda leaf: None if leaf is None else leaf * scale,
        tree,
        is_leaf=lambda x: x is None,
    )


def _tree_divide(tree: Any, denominator: Any) -> Any:
    return jax.tree.map(
        lambda leaf: None if leaf is None else leaf / denominator,
        tree,
        is_leaf=lambda x: x is None,
    )


def _cast_step_leaf(leaf: Any, dtype: Any, reference: Any | None = None) -> Any:
    value = astype_preserving_sharding(leaf, dtype, reference)
    if dtype == jnp.float16 and leaf.dtype != jnp.float16:
        # XLA GPU can elide f32 -> f16 -> f32, including the transposed
        # cast on a loss-scaled gradient. Overflow must reach the guard.
        return jax.lax.optimization_barrier(value)
    return value


def _cast_tree_like(tree: Any, template: Any) -> Any:
    return jax.tree.map(
        lambda leaf, target: (
            None
            if leaf is None
            else _cast_step_leaf(leaf, target.dtype, target)
            if hasattr(target, "dtype")
            else leaf
        ),
        tree,
        template,
        is_leaf=lambda x: x is None,
    )


def _cast_gradient_tree(tree: Any, dtype: Any) -> Any:
    return jax.tree.map(
        lambda leaf: _cast_step_leaf(leaf, gradient_leaf_dtype(leaf.dtype, dtype)),
        tree,
    )


def _advance_step_counters(
    counters: StepCounters,
    *,
    status: UpdateStatus,
    committed: Any,
    schedule_counter: StepCounter,
    dynamic_loss_scale: bool,
) -> StepCounters:
    one = jnp.asarray(1, dtype=jnp.int32)
    applied = jnp.asarray(status.update_applied, dtype=jnp.int32)
    attempted = jnp.asarray(jnp.logical_not(status.accumulating), dtype=jnp.int32)
    if schedule_counter == "attempt":
        schedule_inc = attempted
    elif schedule_counter == "micro":
        schedule_inc = one
    else:
        schedule_inc = applied
    loss_scale_inc = (
        jnp.asarray(committed, dtype=jnp.int32)
        if dynamic_loss_scale
        else jnp.asarray(0, dtype=jnp.int32)
    )
    return StepCounters(
        microstep=counters.microstep + one,
        attempted_update=counters.attempted_update + attempted,
        successful_update=counters.successful_update + applied,
        schedule_step=counters.schedule_step + schedule_inc,
        rank_step=counters.rank_step + applied,
        average_step=counters.average_step + applied,
        loss_scale_growth_step=counters.loss_scale_growth_step + loss_scale_inc,
    )


def _scale_loss_value(value: Any, loss_scale: Any, *, has_aux: bool) -> tuple[Any, Any]:
    if has_aux:
        loss, _ = value
        return loss * loss_scale, value
    return value * loss_scale, value


def _clone_model_state(model_state: Any | None) -> Any | None:
    # A stateful forward may consume its container; retain the original for rollback.
    # Rebuild only the PyTree structure, sharing the array leaves.
    return jax.tree.map(lambda leaf: leaf, model_state)


def _scale_stateful_loss_value(
    value_and_state: tuple[Any, Any | None],
    loss_scale: Any,
    *,
    has_aux: bool,
) -> tuple[Any, tuple[Any, Any | None]]:
    value, new_model_state = value_and_state
    return _primary_loss(value, has_aux=has_aux) * loss_scale, (
        value,
        new_model_state,
    )


def _primary_loss(value: Any, *, has_aux: bool) -> Any:
    if has_aux:
        loss, _ = value
        return loss
    return value


def _current_loss_scale(
    state: LossScaleState | None,
    precision: PrecisionConfig,
) -> Any:
    if precision.loss_scale == "none":
        return jnp.asarray(1.0, dtype=jnp.float32)
    if state is None:
        return jnp.asarray(precision.static_loss_scale, dtype=jnp.float32)
    return state.loss_scale


def _updated_loss_scale_state(
    state: LossScaleState | None,
    *,
    grads_finite: Any,
    accepted: Any,
    precision: PrecisionConfig,
) -> LossScaleState | None:
    if precision.loss_scale == "none":
        return None
    if state is None:
        state = cast(LossScaleState, init_loss_scale_state(precision))
    if precision.loss_scale == "static":
        return state

    success_tracker = state.growth_tracker + jnp.asarray(1, dtype=jnp.int32)
    should_grow = success_tracker >= precision.growth_interval
    grown_scale = jnp.where(
        should_grow,
        jnp.minimum(
            state.loss_scale * precision.growth_factor, precision.max_loss_scale
        ),
        state.loss_scale,
    )
    grown_tracker = jnp.where(
        should_grow,
        jnp.asarray(0, dtype=jnp.int32),
        success_tracker,
    )
    backed_off_scale = jnp.maximum(
        state.loss_scale * precision.backoff_factor, precision.min_loss_scale
    )
    # The caller supplies the loss and gradient vote independently of the
    # candidate update. Reducing the scale cannot fix an invalid optimizer slot.
    succeeded = jnp.logical_and(grads_finite, accepted)
    return LossScaleState(
        loss_scale=jnp.where(
            succeeded,
            grown_scale,
            jnp.where(grads_finite, state.loss_scale, backed_off_scale),
        ),
        growth_tracker=jnp.where(
            succeeded,
            grown_tracker,
            jnp.where(
                grads_finite, state.growth_tracker, jnp.asarray(0, dtype=jnp.int32)
            ),
        ),
    )


def _tree_all_finite(tree: Any) -> Any:
    return _tree_inexact_all_finite(tree, check_python_scalars=False)


def _select_tree(condition: Any, true_tree: Any, false_tree: Any) -> Any:
    cond_b = jnp.asarray(condition, dtype=jnp.bool_)
    return jax.tree.map(
        lambda true_leaf, false_leaf: (
            None if true_leaf is None else _select_scalar(cond_b, true_leaf, false_leaf)
        ),
        true_tree,
        false_tree,
        is_leaf=lambda x: x is None,
    )


def _agree_across_axes(flag: Any, optimizer: OptimizerBundle) -> Any:
    """Return whether ``flag`` holds on every parameter-partition participant.

    The axes are the ones global-norm clipping reduces over, so they must be
    bound by ``shard_map``, ``pmap``, or ``vmap`` whenever they are declared.
    """

    return _all_partitions_finite(
        flag, optimizer.gradient_policy.resolve_partition_axes()
    )


def _apply_parameter_updates(
    params: Any,
    updates: Any,
    optimizer: OptimizerBundle,
    key: jax.Array | None,
    *,
    frozen: Any = _UNSET,
) -> Any:
    if optimizer.precision_config.parameter_rounding != "stochastic":
        return optimizer.apply_updates(params, updates, stochastic=False, frozen=frozen)
    partition_axes = optimizer.gradient_policy.resolve_partition_axes()
    if partition_axes is not None:
        # Parameter shards need independent noise; replicas share the key so
        # replicated parameters stay identical.
        key = jax.random.fold_in(
            cast(jax.Array, key), jax.lax.axis_index(partition_axes)
        )
    return optimizer.apply_updates(
        params, updates, key=key, stochastic=True, frozen=frozen
    )


def _guard_objective(optimizer, grads, objective):
    # Gradient-only transforms cannot observe a bad objective with finite derivatives.
    if optimizer.gradient_policy.nonfinite == "skip":
        finite = _tree_all_finite(objective)
        return jax.tree.map(
            lambda g: jnp.where(finite, g, jnp.full_like(g, jnp.nan)), grads
        )
    return grads


def _unscale_gradients(
    optimizer: OptimizerBundle,
    scaled_grads: Any,
    scale: Any,
    loss: Any,
) -> tuple[Any, Any]:
    """Return unscaled gradients in the gradient dtype and their finiteness."""

    if loss is not None and optimizer.accumulation_config.steps > 1:
        # The window's finite guard sees only gradients. A nonfinite loss can
        # have finite derivatives, so carry its failure into the accumulator.
        scale = jnp.where(jnp.isfinite(loss), scale, jnp.nan)
    grads = _tree_divide(scaled_grads, scale)
    grads = _cast_gradient_tree(grads, optimizer.precision_config.gradient_dtype)
    return grads, _agree_across_axes(_tree_all_finite((loss, grads)), optimizer)


def _resolve_master_params(
    visible_params: Any,
    master_params: Any | None,
    precision: PrecisionConfig,
) -> Any | None:
    if master_params is None:
        return make_master_params(visible_params, precision)
    _check_master_params(visible_params, master_params, precision)
    return master_params


def _check_master_params(
    visible_params: Any,
    master_params: Any,
    precision: PrecisionConfig,
) -> None:
    """Reject caller-supplied masters that the policy or the params rule out."""

    _MasterStoragePolicy.from_precision(visible_params, precision).check_aux(
        visible_params, master_params
    )


def _check_step_state_masters(
    visible_params: Any,
    step_state: TrainState,
    optimizer: OptimizerBundle,
) -> None:
    if step_state.master_params is None and uses_master_params(
        visible_params, optimizer.precision_config
    ):
        # Creating masters here would change the state structure between calls.
        raise ValueError(
            "TrainState.master_params is None but the precision policy "
            "keeps master parameters; build the state with init_train_state."
        )


def _advance_step_state(
    step_state: TrainState,
    optimizer: OptimizerBundle,
    *,
    status: UpdateStatus,
    committed: Any,
    optimizer_state: Any,
    model_state: Any | None,
    master_params: Any | None,
    loss_scale: LossScaleState | None,
    rng: RNGStreams | None,
    accumulation: AccumulationState | None = None,
) -> TrainState:
    next_accumulation = (
        replace(
            step_state.accumulation,
            microsteps_in_window=jnp.asarray(
                status.microsteps_in_window,
                dtype=jnp.asarray(step_state.accumulation.microsteps_in_window).dtype,
            ),
        )
        if accumulation is None
        else accumulation
    )
    return replace(
        step_state,
        optimizer_state=optimizer_state,
        model_state=model_state,
        master_params=master_params,
        accumulation=next_accumulation,
        loss_scale=loss_scale,
        counters=_advance_step_counters(
            step_state.counters,
            status=status,
            committed=committed,
            schedule_counter=optimizer.schedule_config.step_counter,
            dynamic_loss_scale=optimizer.precision_config.loss_scale == "dynamic",
        ),
        rng=rng,
    )


def _validate_freeze_model_state_after_steps(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        raise ValueError(
            "freeze_model_state_after_steps must be None or a non-negative integer."
        )
    return int(value)


def _zero_model_state_template(model_state: Any) -> Any:
    """Reserve working precision before the reduction policy is known."""

    return jax.tree.map(
        lambda leaf: (
            leaf
            if leaf is None or not hasattr(leaf, "dtype")
            else zeros_like_preserving_sharding(
                leaf,
                jnp.float32
                if leaf.dtype in (jnp.bfloat16, jnp.float16)
                else leaf.dtype,
            )
        ),
        model_state,
        is_leaf=lambda x: x is None,
    )


def _model_state_is_finite(
    state_policy: str,
    model_state: Any | None,
    optimizer: OptimizerBundle,
) -> jax.Array:
    if (
        state_policy not in ("microbatch_sequential", "optimizer_step_aggregate")
        or model_state is None
    ):
        return jnp.asarray(True)
    return _agree_across_axes(_tree_all_finite(model_state), optimizer)


def _commit_single_step_model_state(
    state_policy: str,
    old_state: Any | None,
    proposed_state: Any | None,
    grad_committed: Any,
    *,
    optimizer: OptimizerBundle,
    model_state_aggregator: ModelStateAggregator | None = None,
    unfrozen: Any | None = None,
) -> tuple[Any | None, Any]:
    if state_policy in {"frozen", "external"} or proposed_state is None:
        return old_state, grad_committed
    if old_state is None:
        return None, grad_committed
    proposed_finite = _model_state_is_finite(state_policy, proposed_state, optimizer)
    if state_policy == "optimizer_step_aggregate":
        if model_state_aggregator is None:
            raise NotImplementedError(
                "optimizer_step_aggregate requires a model-provided state "
                "aggregation hook."
            )
        merged = (
            model_state_aggregator.commit_step(old_state, proposed_state)
            if isinstance(model_state_aggregator, _LeafStateAggregator)
            else model_state_aggregator(old_state, proposed_state)
        )
        state_finite = jnp.logical_and(
            proposed_finite,
            _agree_across_axes(_tree_all_finite(merged), optimizer),
        )
    else:
        merged = proposed_state
        state_finite = proposed_finite
    combined_finite = jnp.logical_and(grad_committed, state_finite)
    should_update = (
        combined_finite
        if unfrozen is None
        else jnp.logical_and(combined_finite, unfrozen)
    )
    next_state = _select_tree(should_update, merged, old_state)
    return next_state, combined_finite


def _commit_model_state_and_advance(
    step_state: TrainState,
    optimizer: OptimizerBundle,
    *,
    state_policy: str,
    model_state_aggregator: ModelStateAggregator | None,
    freeze_model_state_after_steps: int | None,
    status: UpdateStatus,
    grad_committed: Any,
    proposed_model_state: Any | None,
    optimizer_state: Any,
    master_params: Any | None,
    loss_scale: LossScaleState | None,
    rng: RNGStreams | None,
) -> tuple[TrainState, Any]:
    old_model_state = step_state.model_state
    acc = step_state.accumulation
    accumulates = optimizer.accumulation_config.steps > 1
    unfrozen = (
        None
        if freeze_model_state_after_steps is None
        else step_state.counters.successful_update < freeze_model_state_after_steps
    )
    next_accumulation: AccumulationState | None = None

    if (
        state_policy != "optimizer_step_aggregate"
        or not accumulates
        or old_model_state is None
    ):
        next_model_state, combined_all_finite = _commit_single_step_model_state(
            state_policy,
            old_model_state,
            proposed_model_state,
            grad_committed,
            optimizer=optimizer,
            model_state_aggregator=model_state_aggregator,
            unfrozen=unfrozen,
        )
    else:
        if proposed_model_state is None:
            raise ValueError(
                "With optimizer_step_aggregate, the loss must return a model state "
                "on every microbatch when the model has state."
            )
        if model_state_aggregator is None:
            raise NotImplementedError(
                "optimizer_step_aggregate requires a model-provided state aggregation hook."
            )
        if acc.pending_model_state is None:
            raise ValueError(
                "make_train_step with state_policy='optimizer_step_aggregate' "
                "and accumulation.steps > 1 requires TrainState.accumulation."
                "pending_model_state to be initialized; build step_state with "
                "init_train_state(bundle, trainable, model_state=..., "
                "state_policy='optimizer_step_aggregate') or omit state_policy."
            )

        proposed_finite = _model_state_is_finite(
            state_policy, proposed_model_state, optimizer
        )
        next_microsteps = jnp.asarray(
            status.microsteps_in_window,
            dtype=jnp.asarray(acc.microsteps_in_window).dtype,
        )
        window_count = acc.microsteps_in_window + jnp.asarray(1, dtype=jnp.int32)
        boundary = jnp.logical_not(status.accumulating)
        window_closed = jnp.logical_and(boundary, next_microsteps == 0)
        boundary_rolled_back = jnp.logical_and(boundary, jnp.logical_not(window_closed))
        window_model_state_finite = jnp.logical_and(acc.all_finite, proposed_finite)

        if isinstance(model_state_aggregator, _LeafStateAggregator):
            seeded = model_state_aggregator.seed_window(
                old_model_state, proposed_model_state
            )
            reduced = model_state_aggregator.reduce_window(
                acc.pending_model_state, proposed_model_state, window_count
            )
            candidate_pending = _select_tree(
                acc.pending_model_state_valid, reduced, seeded
            )
            committed_state = model_state_aggregator.commit_step(
                old_model_state, candidate_pending
            )
        else:
            base = _select_tree(
                acc.pending_model_state_valid,
                acc.pending_model_state,
                old_model_state,
            )
            # Binary callbacks retain their model-state dtype contract.
            committed_state = model_state_aggregator(
                _cast_tree_like(base, old_model_state), proposed_model_state
            )
            candidate_pending = committed_state

        step_ok = jnp.logical_and(grad_committed, window_model_state_finite)
        next_pending_in_window = _select_tree(
            step_ok,
            _cast_tree_like(candidate_pending, acc.pending_model_state),
            acc.pending_model_state,
        )
        next_valid_in_window = jnp.where(
            step_ok, jnp.asarray(True), acc.pending_model_state_valid
        )
        committed_finite = jnp.logical_and(
            step_ok,
            _agree_across_axes(_tree_all_finite(committed_state), optimizer),
        )
        boundary_commit = jnp.logical_and(status.update_applied, committed_finite)
        should_update = (
            boundary_commit
            if unfrozen is None
            else jnp.logical_and(boundary_commit, unfrozen)
        )
        next_model_state = _select_tree(should_update, committed_state, old_model_state)

        # Reset pending_model_state to a fresh zeroed template when the window
        # closes so donated TrainState arguments never alias model_state
        # buffers. If a boundary candidate overflowed and rolled back optimizer
        # state (next_microsteps > 0), keep the pending window aligned with it.
        reset_pending = _zero_model_state_template(old_model_state)
        next_accumulation = replace(
            acc,
            microsteps_in_window=next_microsteps,
            all_finite=jnp.where(
                window_closed,
                jnp.asarray(True),
                jnp.where(boundary_rolled_back, acc.all_finite, step_ok),
            ),
            pending_model_state=_select_tree(
                window_closed, reset_pending, next_pending_in_window
            ),
            pending_model_state_valid=jnp.where(
                window_closed, jnp.asarray(False), next_valid_in_window
            ),
        )
        combined_all_finite = jnp.where(boundary, committed_finite, step_ok)

    next_step_state = _advance_step_state(
        step_state,
        optimizer,
        status=status,
        committed=grad_committed,
        optimizer_state=optimizer_state,
        model_state=next_model_state,
        master_params=master_params,
        loss_scale=loss_scale,
        rng=rng,
        accumulation=next_accumulation,
    )
    return next_step_state, combined_all_finite


def _window_accumulation_state(
    accumulation: AccumulationConfig,
    *,
    pending_model_state: Any | None = None,
) -> AccumulationState:
    """Track the window position, validity and any pending model state.

    Composite steps accumulate gradients in the optimizer state, so the record
    holds no gradient-sized buffer.
    """

    return AccumulationState(
        grad_numerator=None,
        loss_sum=jnp.asarray(0, dtype=accumulation.accumulate_dtype),
        normalizer=jnp.asarray(0, dtype=accumulation.accumulate_dtype),
        metric_sums={},
        metric_normalizers={},
        aux_sums={},
        aux_normalizers={},
        microsteps_in_window=jnp.asarray(0, dtype=jnp.int32),
        all_finite=jnp.asarray(True),
        pending_model_state=pending_model_state,
        pending_model_state_valid=jnp.asarray(False),
    )


def _microsteps_or_zero(opt_state: Any) -> jax.Array:
    pending = _pending_microsteps(opt_state)
    if pending is None:
        return jnp.asarray(0, dtype=jnp.int32)
    return jnp.asarray(pending, dtype=jnp.int32)


def _promote_accumulator(value: Any, dtype: Any) -> Any:
    """Widen a floating value to the accumulation dtype without narrowing it."""

    if (
        value is None
        or not hasattr(value, "dtype")
        or not jnp.issubdtype(value.dtype, jnp.inexact)
    ):
        return value
    return astype_preserving_sharding(value, jnp.promote_types(value.dtype, dtype))


def _promote_accumulator_tree(tree: Any, dtype: Any) -> Any:
    return jax.tree.map(
        lambda leaf: _promote_accumulator(leaf, dtype),
        tree,
        is_leaf=lambda x: x is None,
    )


def _promote_loss_bundle(bundle: LossBundle, dtype: Any) -> LossBundle:
    """Promote a bundle's sums and normalizers, leaving its model state alone."""

    def promote(value):
        if hasattr(value, "dtype") and (
            value.dtype == jnp.bool_
            or (jnp.issubdtype(value.dtype, jnp.integer) and value.dtype.itemsize < 4)
        ):
            return astype_preserving_sharding(value, jnp.int32)
        return _promote_accumulator(value, dtype)

    return _map_loss_totals(bundle, promote)


def _require_unary_projection(optimizer: OptimizerBundle, caller: str) -> None:
    if optimizer.project_params_takes_frozen:
        raise ValueError(
            f"{caller} does not accept a dynamic `frozen` argument, so it cannot "
            "run a bundle with project_params_takes_frozen=True; use "
            "make_train_step or make_sam_train_step instead."
        )


def _require_rng_free_rounding(optimizer: OptimizerBundle, helper: str) -> None:
    if optimizer.precision_config.parameter_rounding == "stochastic":
        raise ValueError(
            f"{helper} carries no RNG, so it cannot apply "
            f"parameter_rounding='stochastic'; use {_RNG_STEPS}."
        )


def _check_accumulation_guard(optimizer: OptimizerBundle, helper: str) -> None:
    if (
        optimizer.accumulation_config.steps > 1
        and optimizer.gradient_policy.nonfinite != "skip"
    ):
        raise NotImplementedError(
            f"{helper} discards nonfinite accumulation windows through the "
            "bundle's finite guard; accumulation requires "
            "GradientPolicy(nonfinite='skip')."
        )


def _check_direct_precision(
    optimizer: OptimizerBundle,
    helper: str,
    *,
    allows_stochastic_rounding: bool = False,
) -> None:
    """Warn or fail when a direct-parameter helper cannot honor the precision policy."""

    if optimizer.precision_config.master_params == "split":
        raise ValueError(
            f"{helper} updates parameters directly and cannot run with "
            "precision.master_params='split'; use make_train_step, "
            "make_sam_train_step, or a master-aware step builder."
        )
    if not allows_stochastic_rounding:
        _require_rng_free_rounding(optimizer, helper)
    ignored = []
    report = optimizer.report.precision
    if report is not None and report.master_params:
        ignored.append("master parameters")
    if optimizer.precision_config.loss_scale != "none":
        ignored.append("loss scaling")
    if ignored:
        warnings.warn(
            f"{helper} updates the supplied parameters directly and ignores the "
            f"bundle's {' and '.join(ignored)}; use make_train_step or "
            "make_sam_train_step to honor them.",
            UserWarning,
            stacklevel=3,
        )


def _check_state_policy(
    state_policy: str,
    model_state_aggregator: ModelStateAggregator | None = None,
) -> None:
    if state_policy not in {
        "frozen",
        "microbatch_sequential",
        "optimizer_step_aggregate",
        "external",
    }:
        raise ValueError(f"unknown model state policy: {state_policy!r}.")
    if state_policy == "optimizer_step_aggregate" and model_state_aggregator is None:
        raise NotImplementedError(
            "optimizer_step_aggregate requires a model-provided state aggregation hook."
        )
    if (
        model_state_aggregator is not None
        and state_policy != "optimizer_step_aggregate"
    ):
        raise ValueError(
            "model_state_aggregator is only supported with "
            "state_policy='optimizer_step_aggregate'."
        )


def _next_forward_key(rng: RNGStreams | None) -> tuple[RNGStreams | None, Any | None]:
    if rng is None:
        return None, None
    forward, forward_key = jax.random.split(rng.forward)
    return replace(rng, forward=forward), forward_key


def _next_sam_key(rng: RNGStreams | None) -> tuple[RNGStreams | None, Any | None]:
    if rng is None:
        return None, None
    sam, sam_key = jax.random.split(rng.sam)
    return replace(rng, sam=sam), sam_key


def _next_quantization_key(
    rng: RNGStreams | None, *, enabled: bool
) -> tuple[RNGStreams | None, Any | None]:
    if not enabled:
        return rng, None
    if rng is None:
        raise ValueError(
            "pass_quantization_key=True draws keys from "
            "RNGStreams.quantization; pass rng from init_rng_streams."
        )
    stream, key = jax.random.split(rng.quantization)
    return replace(rng, quantization=stream), key


def _next_rounding_key(
    rng: RNGStreams | None,
    precision: PrecisionConfig,
) -> tuple[RNGStreams | None, Any | None]:
    if precision.parameter_rounding != "stochastic":
        return rng, None
    if rng is None:
        raise ValueError(
            "parameter_rounding='stochastic' draws keys from "
            "RNGStreams.stochastic_rounding; pass rng from init_rng_streams."
        )
    stream, key = jax.random.split(rng.stochastic_rounding)
    return replace(rng, stochastic_rounding=stream), key


def _commit_rng(
    current: RNGStreams | None,
    candidate: RNGStreams | None,
    *,
    committed: Any,
    update_applied: Any,
) -> RNGStreams | None:
    """Advance consumed streams: rounding keys follow applied updates only."""

    if current is None or candidate is None:
        return current

    committed_b = jnp.asarray(committed, dtype=jnp.bool_)
    applied_b = jnp.asarray(update_applied, dtype=jnp.bool_)

    def pick(condition_b, name):
        return _select_scalar(
            condition_b, getattr(candidate, name), getattr(current, name)
        )

    return RNGStreams(
        forward=pick(committed_b, "forward"),
        sam=pick(committed_b, "sam"),
        stochastic_rounding=pick(applied_b, "stochastic_rounding"),
        quantization=pick(committed_b, "quantization"),
    )


def sam_cost_report(
    plan: TrainingPlanProtocol,
    config: SAMConfig | ASAMConfig | None = None,
) -> dict[str, Any]:
    """Return static cost metadata for a SAM/ASAM training step."""

    config = SAMConfig() if config is None else config
    adaptive = isinstance(config, ASAMConfig)
    mask = _sam_perturb_mask(plan, config)
    perturbation_bytes = 0
    for param, include in zip(
        jax.tree.leaves(plan.trainable, is_leaf=lambda x: x is None),
        jax.tree.leaves(mask, is_leaf=lambda x: x is None),
        strict=True,
    ):
        if param is not None and include:
            perturbation_bytes += int(param.size * param.dtype.itemsize)
    return {
        "method": "ASAM" if adaptive else "SAM",
        "forward_backward_evaluations": 2,
        "perturbation_bytes": perturbation_bytes,
        "rho": config.rho,
        "adaptive": adaptive,
        "eta": config.eta if adaptive else 0.0,
        "norm": config.norm,
    }


def _split_value_aux(value: Any, *, has_aux: bool) -> tuple[Any, Any | None]:
    if not has_aux:
        return value, None
    loss, aux = value
    return loss, aux


def _sam_perturb_mask(
    plan: TrainingPlanProtocol,
    config: SAMConfig | ASAMConfig,
) -> Any:
    group_specs = getattr(plan, "group_specs", {})
    return jax.tree.map(
        lambda label: (
            None
            if label is None
            else _perturb_label(str(label), group_specs.get(str(label)), config)
        ),
        plan.labels,
        is_leaf=lambda x: x is None,
    )


def _perturb_label(label: str, group: Any, config: SAMConfig | ASAMConfig) -> bool:
    terms = {label.lower()}
    if group is not None:
        terms.add(str(getattr(group, "role", "")).lower())
        terms.update(str(tag).lower() for tag in getattr(group, "tags", ()))
    if not config.perturb_bias and any("bias" in term for term in terms):
        return False
    if not config.perturb_norm and any("norm" in term for term in terms):
        return False
    return not (not config.perturb_quant_params and bool(terms & QUANT_PARAM_TERMS))


__all__ = (
    "AccumulatingLossBundleInfo",
    "LeafStateReduction",
    "ModelStateAggregator",
    "SAMStepInfo",
    "StatefulSAMStepInfo",
    "StatefulStepInfo",
    "init_accumulation_state",
    "init_rng_streams",
    "init_step_counters",
    "init_train_state",
    "make_accumulating_loss_bundle_update_step",
    "make_leaf_state_aggregator",
    "make_loss_bundle_update_step",
    "make_loss_scaled_master_update_step",
    "make_master_params",
    "make_master_update_step",
    "make_plan_loss_bundle_update_step",
    "make_plan_loss_scaled_master_update_step",
    "make_plan_master_update_step",
    "make_plan_update_step",
    "make_sam_step",
    "make_sam_train_step",
    "make_skip_attempt_step",
    "make_stateful_loss_scaled_master_update_step",
    "make_stateful_sam_step",
    "make_train_step",
    "make_update_step",
    "sam_cost_report",
)
