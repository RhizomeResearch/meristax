"""Empirical hardware benchmark gates for low-precision compute.

Gates:
- ``--gate fp8_amax``: Measures the interleaved step-time delta
  ``(t_current - t_fixed) / t_current`` between current-scaling
  ``fp8_tensorwise`` and an otherwise-identical fixed-constant-scale FP8 pass
  on ViT-L/14 or ViT-7B with cuDNN attention. Closes delayed scaling if ``< 5%``.
- ``--gate fp8_delayed``: Conditional 3-GEMM delayed-scaling A/B comparison
  against current-scaling ``fp8_tensorwise`` and BF16.
- ``--gate conv1x1``: Measures ConvNeXt-Base / ConvNeXt-Large 1x1 convolutions
  lowered via ``moveaxis + lignax.compute.linear + moveaxis`` against BF16 cuDNN
  ``Conv2d`` (both forward-only and forward+backward).
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.core
import jax.extend.core
import jax.interpreters.ad as jax_ad
import jax.interpreters.batching as jax_batching
import jax.interpreters.mlir as jax_mlir
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lignax
import lignax.compute as lc
import optax

import meristax.quantize as mxq
from meristax.core.layers import with_attention_implementation
from meristax.vision.models import (
    VisionTransformer,
    convnext_base,
    convnext_large,
    dinov2_vitl14_reg,
)

_E4M3_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
_E5M2_MAX = float(jnp.finfo(jnp.float8_e5m2).max)

_emit_amax_p = jax.extend.core.Primitive("bench_emit_amax")
_emit_amax_p.def_impl(lambda x, *, slot: x)
_emit_amax_p.def_abstract_eval(
    lambda x, *, slot: jax.core.ShapedArray(x.shape, x.dtype)
)
jax_mlir.register_lowering(_emit_amax_p, lambda ctx, x, *, slot: [x])


def _emit_amax_batch(args, dims, *, slot):
    (x,) = args
    (d,) = dims
    val = jnp.max(x, axis=d) if d is not None else x
    return _emit_amax_p.bind(val, slot=slot), None


jax_batching.primitive_batchers[_emit_amax_p] = _emit_amax_batch
jax_ad.primitive_jvps[_emit_amax_p] = lambda primals, tangents, *, slot: (
    _emit_amax_p.bind(primals[0], slot=slot),
    jax_ad.Zero.from_primal_value(primals[0]),
)


def _qfp8(arr: jax.Array, scale: jax.Array, max_val: float, dtype: Any) -> jax.Array:
    return jnp.clip(arr.astype(jnp.float32) / scale, -max_val, max_val).astype(dtype)


def _dfp8_fprop_impl(x, w, sx, sw):
    xq = _qfp8(x, sx, _E4M3_MAX, jnp.float8_e4m3fn)
    wq = _qfp8(w, sw, _E4M3_MAX, jnp.float8_e4m3fn)
    y = jax.lax.dot_general(
        xq, wq, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    return (y * (sx * sw)).astype(x.dtype)


def _dfp8_dgrad_impl(ct, w, sdy, sw):
    cq = _qfp8(ct, sdy, _E5M2_MAX, jnp.float8_e5m2)
    wq = _qfp8(w, sw, _E4M3_MAX, jnp.float8_e4m3fn)
    dx = jax.lax.dot_general(
        cq, wq, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    return (dx * (sdy * sw)).astype(ct.dtype)


def _dfp8_wgrad_impl(ct, x, sdy, sx):
    cq = _qfp8(ct, sdy, _E5M2_MAX, jnp.float8_e5m2)
    xq = _qfp8(x, sx, _E4M3_MAX, jnp.float8_e4m3fn)
    dw = jax.lax.dot_general(
        cq, xq, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    return (dw * (sdy * sx)).astype(ct.dtype)


def _coalesce_first_batch(prim, args, dims, out_dim, **params):
    first, *rest = args
    first_d, *rest_d = dims
    assert all(d is None for d in rest_d)
    if first_d is None:
        return prim.bind(first, *rest, **params), None
    first_m = jnp.moveaxis(first, first_d, 0)
    b, m, k = first_m.shape
    y = prim.bind(first_m.reshape(b * m, k), *rest, **params)
    return y.reshape(b, m, out_dim), 0


_dfp8_fprop_p = jax.extend.core.Primitive("bench_dfp8_fprop")
_dfp8_fprop_p.def_impl(_dfp8_fprop_impl)
_dfp8_fprop_p.def_abstract_eval(
    lambda x, w, sx, sw: jax.core.ShapedArray((x.shape[0], w.shape[0]), x.dtype)
)
jax_mlir.register_lowering(
    _dfp8_fprop_p, jax_mlir.lower_fun(_dfp8_fprop_impl, multiple_results=False)
)
jax_batching.primitive_batchers[_dfp8_fprop_p] = lambda args, dims: (
    _coalesce_first_batch(_dfp8_fprop_p, args, dims, args[1].shape[0])
)

_dfp8_dgrad_exec_p = jax.extend.core.Primitive("bench_dfp8_dgrad_exec")
_dfp8_dgrad_exec_p.def_impl(_dfp8_dgrad_impl)
_dfp8_dgrad_exec_p.def_abstract_eval(
    lambda ct, w, sdy, sw: jax.core.ShapedArray((ct.shape[0], w.shape[1]), ct.dtype)
)
jax_mlir.register_lowering(
    _dfp8_dgrad_exec_p, jax_mlir.lower_fun(_dfp8_dgrad_impl, multiple_results=False)
)

_dfp8_wgrad_exec_p = jax.extend.core.Primitive("bench_dfp8_wgrad_exec")
_dfp8_wgrad_exec_p.def_impl(_dfp8_wgrad_impl)
_dfp8_wgrad_exec_p.def_abstract_eval(
    lambda ct, x, sdy, sx: jax.core.ShapedArray((ct.shape[1], x.shape[1]), ct.dtype)
)
jax_mlir.register_lowering(
    _dfp8_wgrad_exec_p, jax_mlir.lower_fun(_dfp8_wgrad_impl, multiple_results=False)
)

_dfp8_dgrad_adj_p = jax.extend.core.Primitive("bench_dfp8_dgrad_adj")
_dfp8_dgrad_adj_p.def_abstract_eval(
    lambda tx, w, sdy, sw, *, slot: jax.core.ShapedArray(
        (tx.shape[0], w.shape[0]), tx.dtype
    )
)


def _dfp8_dgrad_adj_transpose(ct, tx, w, sdy, sw, *, slot):
    if type(ct) is jax_ad.Zero:
        return jax_ad.Zero.from_primal_value(tx), None, None, None
    _ = _emit_amax_p.bind(jnp.max(jnp.abs(ct.astype(jnp.float32))), slot=3 * slot + 2)
    dx = _dfp8_dgrad_exec_p.bind(ct, w, sdy, sw)
    return dx, None, None, None


jax_batching.primitive_batchers[_dfp8_dgrad_adj_p] = lambda args, dims, *, slot: (
    _coalesce_first_batch(_dfp8_dgrad_adj_p, args, dims, args[1].shape[0], slot=slot)
)
jax_ad.primitive_transposes[_dfp8_dgrad_adj_p] = _dfp8_dgrad_adj_transpose

_dfp8_wgrad_adj_p = jax.extend.core.Primitive("bench_dfp8_wgrad_adj")
_dfp8_wgrad_adj_p.def_abstract_eval(
    lambda x, tw, sdy, sx: jax.core.ShapedArray((x.shape[0], tw.shape[0]), x.dtype)
)


def _dfp8_wgrad_adj_transpose(ct, x, tw, sdy, sx):
    if type(ct) is jax_ad.Zero:
        return None, jax_ad.Zero.from_primal_value(tw), None, None
    dw = _dfp8_wgrad_exec_p.bind(ct, x, sdy, sx)
    return None, dw, None, None


jax_batching.primitive_batchers[_dfp8_wgrad_adj_p] = lambda args, dims: (
    _coalesce_first_batch(_dfp8_wgrad_adj_p, args, dims, args[1].shape[0])
)
jax_ad.primitive_transposes[_dfp8_wgrad_adj_p] = _dfp8_wgrad_adj_transpose


@functools.partial(jax.custom_jvp, nondiff_argnums=(5,))
def _delayed_fp8_matmul(
    x: jax.Array,
    w: jax.Array,
    sx: jax.Array,
    sw: jax.Array,
    sdy: jax.Array,
    slot: int,
) -> jax.Array:
    del sdy
    x_2d = x.reshape(-1, x.shape[-1])
    _ = _emit_amax_p.bind(jnp.max(jnp.abs(x_2d.astype(jnp.float32))), slot=3 * slot)
    _ = _emit_amax_p.bind(jnp.max(jnp.abs(w.astype(jnp.float32))), slot=3 * slot + 1)
    y_2d = _dfp8_fprop_p.bind(x_2d, w, sx, sw)
    return y_2d.reshape(*x.shape[:-1], w.shape[0])


@_delayed_fp8_matmul.defjvp
def _delayed_fp8_matmul_jvp(slot: int, primals, tangents):
    x, w, sx, sw, sdy = primals
    tx, tw, _, _, _ = tangents
    x_2d = x.reshape(-1, x.shape[-1])
    _ = _emit_amax_p.bind(
        jax.lax.stop_gradient(jnp.max(jnp.abs(x_2d.astype(jnp.float32)))),
        slot=3 * slot,
    )
    _ = _emit_amax_p.bind(
        jax.lax.stop_gradient(jnp.max(jnp.abs(w.astype(jnp.float32)))),
        slot=3 * slot + 1,
    )
    y_2d = _dfp8_fprop_p.bind(x_2d, w, sx, sw)
    ty_2d = None
    if type(tx) is not jax.custom_derivatives.SymbolicZero:
        ty_2d = _dfp8_dgrad_adj_p.bind(
            tx.reshape(-1, tx.shape[-1]), w, sdy, sw, slot=slot
        )
    if type(tw) is not jax.custom_derivatives.SymbolicZero:
        tw_out = _dfp8_wgrad_adj_p.bind(x_2d, tw, sdy, sx)
        ty_2d = tw_out if ty_2d is None else (ty_2d + tw_out)
    out_shape = (*x.shape[:-1], w.shape[0])
    if ty_2d is None:
        return y_2d.reshape(out_shape), jnp.zeros(out_shape, dtype=y_2d.dtype)
    return y_2d.reshape(out_shape), ty_2d.reshape(out_shape)


_ACTIVE_DELAYED_SCALES: list[jax.Array] = []


class _BenchDelayedFp8Linear(eqx.Module):
    """Benchmark-only 3-GEMM delayed-scaling FP8 linear with batched dispatch."""

    _is_batched_dispatch: ClassVar[bool] = True
    _needs_key: ClassVar[bool] = False
    weight: jax.Array
    bias: jax.Array | None
    slot: int = eqx.field(static=True)

    def _call_batched(
        self,
        x: jax.Array,
        *,
        key: Any = None,
        inference: bool | None = None,
        site: int | None = 0,
        flatten_leading: bool = False,
    ) -> jax.Array:
        del key, inference, site, flatten_leading
        scales = _ACTIVE_DELAYED_SCALES[-1]
        base = 3 * self.slot
        y = _delayed_fp8_matmul(
            x,
            self.weight,
            scales[base],
            scales[base + 1],
            scales[base + 2],
            self.slot,
        )
        if self.bias is not None:
            y = y + self.bias.astype(y.dtype)
        return y

    def __call__(
        self,
        x: jax.Array,
        *,
        key: Any = None,
        inference: bool | None = None,
    ) -> jax.Array:
        return self._call_batched(x, key=key, inference=inference)


def _harvest_emitted_amaxes(
    closed_jaxpr: jax.extend.core.ClosedJaxpr,
    n_slots: int,
) -> jax.extend.core.ClosedJaxpr:
    """Append all ``_emit_amax_p`` outputs (sorted by slot) to a ClosedJaxpr."""
    jaxpr = closed_jaxpr.jaxpr
    slot_vars: dict[int, Any] = {}
    for eqn in jaxpr.eqns:
        if eqn.primitive is _emit_amax_p:
            slot_vars[int(eqn.params["slot"])] = eqn.outvars[0]
    if len(slot_vars) != n_slots:
        raise RuntimeError(
            f"Expected {n_slots} emitted amax slots, harvested {len(slot_vars)}."
        )
    extra_outvars = [slot_vars[i] for i in range(n_slots)]
    new_jaxpr = jaxpr.replace(outvars=[*jaxpr.outvars, *extra_outvars])
    return closed_jaxpr.replace(jaxpr=new_jaxpr)


@dataclasses.dataclass(frozen=True)
class _FixedScaleFp8Quantizer:
    """Zero-amax constant-scale FP8 quantizer sharing fp8_tensorwise's Encoding."""

    encoding: lignax.Encoding
    scale_value: float = 1.0
    requires_key: bool = False
    contracting_multiple: int = 1

    def quantize_operand(
        self, x_canon: jax.Array, *, key: Any, ctx: Any
    ) -> lignax.QArray:
        del key, ctx
        layout = self.encoding.layout(
            tuple(int(d) for d in x_canon.shape),
            str(jnp.dtype(x_canon.dtype)),
            packed=False,
        )
        scale = jnp.full(layout.scale.shape, self.scale_value, dtype=layout.scale.dtype)
        fmt_dtype = jnp.dtype(self.encoding.format.native_dtype)
        codes = (x_canon.astype(jnp.float32) / scale).astype(fmt_dtype)
        return lignax.QArray.from_parts(
            codes,
            scale,
            self.encoding,
            zero_point=None,
            global_scale=None,
            compute_dtype=str(jnp.dtype(x_canon.dtype)),
            packed=False,
            pad_last=0,
        )


def _fixed_fp8_tensorwise_policy() -> lc.Policy:
    base = lc.presets.fp8_tensorwise
    assert isinstance(base.fprop, lc.GemmSpec)
    assert isinstance(base.grad_lhs, lc.GemmSpec)
    assert isinstance(base.grad_rhs, lc.GemmSpec)
    e4m3 = _FixedScaleFp8Quantizer(base.fprop.lhs.encoding)
    e5m2 = _FixedScaleFp8Quantizer(base.grad_lhs.lhs.encoding)
    return lc.Policy(
        fprop=lc.GemmSpec(e4m3, e4m3),
        grad_lhs=lc.GemmSpec(e5m2, e4m3),
        grad_rhs=lc.GemmSpec(e5m2, e4m3),
        pad_contracting=base.pad_contracting,
        qarray_bwd=base.qarray_bwd,
    )


class _BenchConv1x1(eqx.Module):
    """Benchmark-only channels-first 1x1 Conv lowered via moveaxis + compute.linear."""

    weight: jax.Array
    bias: jax.Array | None
    policy: Any = eqx.field(static=True)
    backend: str = eqx.field(static=True)
    require_hardware: bool = eqx.field(static=True)
    quant_key: jax.Array | None = None

    @classmethod
    def from_conv2d(
        cls,
        conv: eqx.nn.Conv2d,
        policy: lc.Policy,
        *,
        backend: str = "native",
        require_hardware: bool = True,
    ) -> _BenchConv1x1:
        w = conv.weight.reshape(conv.out_channels, conv.in_channels)
        b = None if conv.bias is None else conv.bias.reshape(conv.out_channels)
        return cls(
            weight=w,
            bias=b,
            policy=policy,
            backend=backend,
            require_hardware=require_hardware,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        # x: (C_in, H, W)
        x_hwc = jnp.moveaxis(x, 0, -1)
        y_hwc = lc.linear(
            x_hwc,
            self.weight,
            self.bias,
            policy=self.policy,
            key=self.quant_key,
            backend=self.backend,
            require_hardware=self.require_hardware,
            vmap_axes="coalesce",
        )
        return jnp.moveaxis(y_hwc, -1, 0)


def _cast_bf16(tree: Any) -> Any:
    return jtu.tree_map(
        lambda leaf: (
            leaf.astype(jnp.bfloat16)
            if eqx.is_inexact_array(leaf) and jnp.issubdtype(leaf.dtype, jnp.floating)
            else leaf
        ),
        tree,
    )


class _RematBlock(eqx.Module):
    """Thin activation-checkpointing wrapper for 7B-scale transformer blocks."""

    block: eqx.Module

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return eqx.filter_checkpoint(lambda b, a, kw: b(*a, **kw))(
            self.block, args, kwargs
        )


def _build_vit(model_name: str, *, img_size: int, key: jax.Array) -> eqx.Module:
    if model_name == "vit_l14":
        model = dinov2_vitl14_reg(
            pretrained=False, img_size=img_size, num_classes=1000, key=key
        )
    elif model_name == "vit_7b":
        model = VisionTransformer(
            img_size=img_size,
            patch_size=14,
            in_channels=3,
            dim=4096,
            depths=[40],
            num_heads=[32],
            mlp_ratio=4.0,
            num_classes=1000,
            key=key,
        )
        # Checkpoint every transformer block so 7B fits comfortably on 80 GB H100.
        model = eqx.tree_at(
            lambda m: m.blocks,
            model,
            tuple(
                eqx.tree_at(
                    lambda c: c.blocks,
                    chunk,
                    tuple(_RematBlock(blk) for blk in chunk.blocks),
                )
                for chunk in model.blocks
            ),
        )
    else:
        raise ValueError(f"Unknown ViT benchmark model {model_name!r}.")
    model = with_attention_implementation(_cast_bf16(model), "cudnn")
    return model


def _build_convnext(model_name: str, *, key: jax.Array) -> eqx.Module:
    if model_name == "convnext_base":
        model = convnext_base(pretrained=False, num_classes=1000, key=key)
    elif model_name == "convnext_large":
        model = convnext_large(pretrained=False, num_classes=1000, key=key)
    else:
        raise ValueError(f"Unknown ConvNeXt benchmark model {model_name!r}.")
    return _cast_bf16(model)


def _replace_conv1x1(
    model: eqx.Module, policy: lc.Policy, *, require_hardware: bool = True
) -> eqx.Module:
    def _is_pwconv(node: Any) -> bool:
        return (
            isinstance(node, eqx.nn.Conv2d)
            and tuple(node.kernel_size) == (1, 1)
            and node.groups == 1
            and node.in_channels >= 128
            and node.out_channels >= 128
        )

    def _convert(node: Any) -> Any:
        if _is_pwconv(node):
            return _BenchConv1x1.from_conv2d(
                node, policy, backend="native", require_hardware=require_hardware
            )
        return node

    replaced = jtu.tree_map(_convert, model, is_leaf=_is_pwconv)
    if policy.requires_key:
        idx = 0

        def _bind(node: Any) -> Any:
            nonlocal idx
            if isinstance(node, _BenchConv1x1):
                k = jr.fold_in(jr.PRNGKey(0), idx)
                idx += 1
                return eqx.tree_at(
                    lambda m: m.quant_key, node, k, is_leaf=lambda x: x is None
                )
            return node

        replaced = jtu.tree_map(
            _bind, replaced, is_leaf=lambda n: isinstance(n, _BenchConv1x1)
        )
    return replaced


def _interleaved_benchmark(
    runners: dict[str, Callable[[], Any]],
    *,
    warmup: int,
    steps: int,
) -> dict[str, tuple[float, float]]:
    """Run interleaved warmup + timed steps with jax.block_until_ready."""
    for _ in range(warmup):
        for fn in runners.values():
            jax.block_until_ready(fn())

    timings_ms: dict[str, list[float]] = {name: [] for name in runners}
    names = list(runners.keys())
    for step in range(steps):
        # Alternate execution order to cancel thermal/clock drift.
        order = names if step % 2 == 0 else list(reversed(names))
        for name in order:
            t0 = time.perf_counter()
            out = runners[name]()
            jax.block_until_ready(out)
            t1 = time.perf_counter()
            timings_ms[name].append((t1 - t0) * 1000.0)

    summary: dict[str, tuple[float, float]] = {}
    for name, samples in timings_ms.items():
        med = statistics.median(samples)
        q1, _, q3 = statistics.quantiles(samples, n=4)
        summary[name] = (med, q3 - q1)
    return summary


def _make_train_step(model: eqx.Module, batch_x: jax.Array, batch_y: jax.Array):
    params, static = eqx.partition(model, eqx.is_inexact_array)
    tx = optax.adamw(1e-4)
    opt_state = tx.init(params)

    @jax.jit
    def _step(p, s):
        def _loss(pp):
            m = eqx.combine(pp, static)
            logits = jax.vmap(lambda img: m(img, inference=True))(batch_x)
            return optax.softmax_cross_entropy_with_integer_labels(
                logits.astype(jnp.float32), batch_y
            ).mean()

        loss, grads = jax.value_and_grad(_loss)(p)
        updates, new_s = tx.update(grads, s, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_s, loss

    state_box = [params, opt_state]

    def _run():
        p, s, loss = _step(state_box[0], state_box[1])
        state_box[0] = p
        state_box[1] = s
        return loss

    return _run


def _make_shared_train_runners(
    models: dict[str, eqx.Module],
    batch_x: jax.Array,
    batch_y: jax.Array,
) -> tuple[dict[str, Callable[[], Any]], list[Any], optax.GradientTransformation]:
    """Build interleaved train-step runners sharing one donated (leaves, opt_state).

    All models must share identical trainable leaf shapes and order (guaranteed
    between plain ``eqx.nn.Linear`` and ``ComputeLinear`` variants), keeping peak
    VRAM at 1x model+optimizer footprint so 7B benchmarks fit on a single 80 GB GPU.
    """
    first_model = next(iter(models.values()))
    first_params, _ = eqx.partition(first_model, eqx.is_inexact_array)
    shared_leaves, _ = jtu.tree_flatten(first_params)
    tx = optax.adamw(1e-6)
    shared_opt_state = tx.init(shared_leaves)
    state_box: list[Any] = [shared_leaves, shared_opt_state]

    runners: dict[str, Callable[[], Any]] = {}
    for name, model in models.items():
        params, static = eqx.partition(model, eqx.is_inexact_array)
        leaves, treedef = jtu.tree_flatten(params)
        if [a.shape for a in leaves] != [a.shape for a in shared_leaves]:
            raise ValueError(
                f"Model {name!r} trainable leaf shapes do not match baseline."
            )

        @functools.partial(jax.jit, donate_argnums=(0, 1))
        def _step(
            p_leaves,
            s,
            *,
            _treedef=treedef,
            _static=static,
        ):
            def _loss(pl):
                p_tree = jtu.tree_unflatten(_treedef, pl)
                m = eqx.combine(p_tree, _static)
                logits = jax.vmap(lambda img: m(img, inference=True))(batch_x)
                return optax.softmax_cross_entropy_with_integer_labels(
                    logits.astype(jnp.float32), batch_y
                ).mean()

            loss, grads = jax.value_and_grad(_loss)(p_leaves)
            updates, new_s = tx.update(grads, s, p_leaves)
            new_p = optax.apply_updates(p_leaves, updates)
            return new_p, new_s, loss

        def _run(_fn=_step):
            p, s, loss = _fn(state_box[0], state_box[1])
            state_box[0] = p
            state_box[1] = s
            return loss

        runners[name] = _run
    return runners, state_box, tx


def _run_fp8_amax_gate(args: argparse.Namespace) -> list[dict[str, Any]]:
    key = jr.PRNGKey(0)
    bf16_model = _build_vit(args.model, img_size=args.img_size, key=key)
    batch_x = jr.normal(
        jr.PRNGKey(1),
        (args.batch_size, 3, args.img_size, args.img_size),
        dtype=jnp.bfloat16,
    )
    batch_y = jnp.arange(args.batch_size, dtype=jnp.int32) % 1000

    curr_plan = mxq.compute_plan(bf16_model, lc.presets.fp8_tensorwise)
    curr_model = mxq.prepare_compute(
        bf16_model, curr_plan, backend="native", require_hardware=True
    )
    fixed_policy = _fixed_fp8_tensorwise_policy()
    fixed_plan = mxq.compute_plan(bf16_model, fixed_policy)
    fixed_model = mxq.prepare_compute(
        bf16_model, fixed_plan, backend="native", require_hardware=True
    )

    runners, _, _ = _make_shared_train_runners(
        {
            "bf16": bf16_model,
            "fp8_tensorwise_current": curr_model,
            "fp8_tensorwise_fixed": fixed_model,
        },
        batch_x,
        batch_y,
    )
    stats = _interleaved_benchmark(runners, warmup=args.warmup, steps=args.steps)
    t_bf16, _ = stats["bf16"]
    t_curr, _ = stats["fp8_tensorwise_current"]
    t_fixed, _ = stats["fp8_tensorwise_fixed"]
    amax_delta_pct = ((t_curr - t_fixed) / t_curr) * 100.0
    verdict = "PASS" if amax_delta_pct >= 5.0 else "FAIL"

    records: list[dict[str, Any]] = []
    for policy_name, (med, iqr) in stats.items():
        records.append(
            {
                "model": f"{args.model}_{args.img_size}px_b{args.batch_size}",
                "gate": "fp8_amax",
                "policy": policy_name,
                "median_ms": round(med, 3),
                "iqr_ms": round(iqr, 3),
                "speedup_vs_bf16": round(t_bf16 / med, 4),
                "amax_overhead_pct": round(amax_delta_pct, 2),
                "verdict": verdict,
            }
        )
    return records


def _replace_delayed_fp8(
    model: eqx.Module, plan: mxq.ComputePlan
) -> tuple[eqx.Module, int]:
    """Replace planned linears with ``_BenchDelayedFp8Linear`` layers."""
    from meristax.core.layers import ComputeLinear

    prepared = mxq.prepare_compute(model, plan, backend="emulated")
    slot_idx = 0

    def _swap(node: Any) -> Any:
        nonlocal slot_idx
        if isinstance(node, ComputeLinear):
            layer = _BenchDelayedFp8Linear(
                weight=node.weight, bias=node.bias, slot=slot_idx
            )
            slot_idx += 1
            return layer
        return node

    replaced = jtu.tree_map(
        _swap, prepared, is_leaf=lambda n: isinstance(n, ComputeLinear)
    )
    return replaced, slot_idx


def _make_delayed_train_runner(
    delayed_model: eqx.Module,
    n_layers: int,
    shared_state_box: list[Any],
    tx: optax.GradientTransformation,
    batch_x: jax.Array,
    batch_y: jax.Array,
    *,
    history_len: int = 16,
) -> Callable[[], Any]:
    """Build a 3-GEMM delayed-scaling train runner with amax harvesting + history."""
    params, static = eqx.partition(delayed_model, eqx.is_inexact_array)
    leaves, treedef = jtu.tree_flatten(params)
    n_slots = 3 * n_layers
    fp8_max_vec = jnp.array(
        [_E4M3_MAX, _E4M3_MAX, _E5M2_MAX] * n_layers, dtype=jnp.float32
    )
    amax_history = jnp.ones((n_slots, history_len), dtype=jnp.float32)
    scales = jnp.ones((n_slots,), dtype=jnp.float32)

    def _raw_val_and_grad(p_leaves, cur_scales):
        def _loss(pl):
            p_tree = jtu.tree_unflatten(treedef, pl)
            m = eqx.combine(p_tree, static)
            _ACTIVE_DELAYED_SCALES.append(cur_scales)
            try:
                logits = jax.vmap(lambda img: m(img, inference=True))(batch_x)
            finally:
                _ACTIVE_DELAYED_SCALES.pop()
            return optax.softmax_cross_entropy_with_integer_labels(
                logits.astype(jnp.float32), batch_y
            ).mean()

        return jax.value_and_grad(_loss)(p_leaves)

    # Trace once to harvest all forward + backward emitted amaxes into outputs.
    closed_vg, out_tree = jax.make_jaxpr(_raw_val_and_grad, return_shape=True)(
        leaves, scales
    )
    harvested_jaxpr = _harvest_emitted_amaxes(closed_vg, n_slots)
    vg_out_treedef = jtu.tree_structure(out_tree)
    n_orig_out = len(closed_vg.jaxpr.outvars)

    @functools.partial(jax.jit, donate_argnums=(0, 1, 2, 3))
    def _step(p_leaves, s, hist, cur_scales):
        all_outs = jax.core.eval_jaxpr(
            harvested_jaxpr.jaxpr,
            harvested_jaxpr.consts,
            *p_leaves,
            cur_scales,
        )
        loss, grads = jtu.tree_unflatten(vg_out_treedef, all_outs[:n_orig_out])
        amaxes = jnp.stack(all_outs[n_orig_out:], axis=0)
        new_hist = jnp.concatenate([hist[:, 1:], amaxes[:, None]], axis=1)
        new_scales = jnp.maximum(jnp.max(new_hist, axis=1), 1e-12) / fp8_max_vec
        updates, new_s = tx.update(grads, s, p_leaves)
        new_p = optax.apply_updates(p_leaves, updates)
        return new_p, new_s, new_hist, new_scales, loss

    delayed_box: list[Any] = [amax_history, scales]

    def _run():
        p, s, hist, sc, loss = _step(
            shared_state_box[0],
            shared_state_box[1],
            delayed_box[0],
            delayed_box[1],
        )
        shared_state_box[0] = p
        shared_state_box[1] = s
        delayed_box[0] = hist
        delayed_box[1] = sc
        return loss

    return _run


def _run_fp8_delayed_gate(args: argparse.Namespace) -> list[dict[str, Any]]:
    key = jr.PRNGKey(0)
    bf16_model = _build_vit(args.model, img_size=args.img_size, key=key)
    batch_x = jr.normal(
        jr.PRNGKey(1),
        (args.batch_size, 3, args.img_size, args.img_size),
        dtype=jnp.bfloat16,
    )
    batch_y = jnp.arange(args.batch_size, dtype=jnp.int32) % 1000

    curr_plan = mxq.compute_plan(bf16_model, lc.presets.fp8_tensorwise)
    curr_model = mxq.prepare_compute(
        bf16_model, curr_plan, backend="native", require_hardware=True
    )
    delayed_model, n_layers = _replace_delayed_fp8(bf16_model, curr_plan)

    runners, state_box, tx = _make_shared_train_runners(
        {"bf16": bf16_model, "fp8_tensorwise_current": curr_model},
        batch_x,
        batch_y,
    )
    runners["fp8_delayed"] = _make_delayed_train_runner(
        delayed_model, n_layers, state_box, tx, batch_x, batch_y
    )

    stats = _interleaved_benchmark(runners, warmup=args.warmup, steps=args.steps)
    t_bf16, _ = stats["bf16"]
    t_curr, _ = stats["fp8_tensorwise_current"]
    t_del, _ = stats["fp8_delayed"]
    delayed_gain_pct = ((t_curr - t_del) / t_curr) * 100.0
    passed = delayed_gain_pct >= 5.0 and t_del < t_bf16
    verdict = "PASS" if passed else "FAIL"

    records: list[dict[str, Any]] = []
    for policy_name, (med, iqr) in stats.items():
        records.append(
            {
                "model": f"{args.model}_{args.img_size}px_b{args.batch_size}",
                "gate": "fp8_delayed",
                "policy": policy_name,
                "median_ms": round(med, 3),
                "iqr_ms": round(iqr, 3),
                "speedup_vs_bf16": round(t_bf16 / med, 4),
                "delayed_vs_current_pct": round(delayed_gain_pct, 2),
                "verdict": verdict,
            }
        )
    return records


def _run_conv1x1_gate(args: argparse.Namespace) -> list[dict[str, Any]]:
    caps = lc.capabilities()
    if args.policies:
        policy_names = list(args.policies)
    else:
        policy_names = ["fp8_rowwise"]
        if caps.native_scaled_matmul_mxfp8:
            policy_names.append("mxfp8")
        if caps.native_scaled_matmul_nvfp4:
            policy_names.append("nvfp4")

    key = jr.PRNGKey(0)
    bf16_model = _build_convnext(args.model, key=key)
    batch_x = jr.normal(
        jr.PRNGKey(1),
        (args.batch_size, 3, args.img_size, args.img_size),
        dtype=jnp.bfloat16,
    )
    batch_y = jnp.arange(args.batch_size, dtype=jnp.int32) % 1000

    models: dict[str, eqx.Module] = {"bf16": bf16_model}
    for pname in policy_names:
        pol = getattr(lc.presets, pname)
        models[pname] = _replace_conv1x1(bf16_model, pol, require_hardware=True)

    records: list[dict[str, Any]] = []
    for mode in ("forward", "forward_backward"):
        if mode == "forward":
            runners = {
                pname: jax.jit(
                    lambda m=m: jax.vmap(lambda img: m(img, inference=True))(batch_x)
                )
                for pname, m in models.items()
            }
        else:
            runners = {
                pname: _make_train_step(m, batch_x, batch_y)
                for pname, m in models.items()
            }

        stats = _interleaved_benchmark(runners, warmup=args.warmup, steps=args.steps)
        t_bf16, _ = stats["bf16"]
        for pname, (med, iqr) in stats.items():
            speedup = t_bf16 / med
            records.append(
                {
                    "model": f"{args.model}_{args.img_size}px_b{args.batch_size}_{mode}",
                    "gate": "conv1x1",
                    "policy": pname,
                    "median_ms": round(med, 3),
                    "iqr_ms": round(iqr, 3),
                    "speedup_vs_bf16": round(speedup, 4),
                    "verdict": "PASS"
                    if (pname != "bf16" and speedup > 1.0)
                    else "FAIL",
                }
            )
    return records


def _print_table(records: list[dict[str, Any]]) -> None:
    headers = (
        "model",
        "gate",
        "policy",
        "median_ms",
        "iqr_ms",
        "speedup_vs_bf16",
        "verdict",
    )
    print(" | ".join(f"{h:>24}" for h in headers))
    print("-" * (27 * len(headers)))
    for rec in records:
        print(" | ".join(f"{rec[h]!s:>24}" for h in headers))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gate",
        required=True,
        choices=("fp8_amax", "fp8_delayed", "conv1x1"),
    )
    parser.add_argument(
        "--model",
        default=None,
        choices=("vit_l14", "vit_7b", "convnext_base", "convnext_large"),
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--policies", nargs="*", default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.model is None:
        args.model = "convnext_base" if args.gate == "conv1x1" else "vit_l14"
    if args.batch_size is None:
        args.batch_size = 16 if args.model == "vit_7b" else 64

    if args.gate == "fp8_amax":
        records = _run_fp8_amax_gate(args)
    elif args.gate == "fp8_delayed":
        records = _run_fp8_delayed_gate(args)
    else:
        records = _run_conv1x1_gate(args)

    _print_table(records)
    print("\nJSON:")
    print(json.dumps(records, indent=2))
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(records, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
