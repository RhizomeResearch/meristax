"""Empirical hardware benchmarks for low-precision compute.

- ``--gate fp8_amax`` compares current tensorwise FP8 with an FP8 control
  that fixes scales at one. This changes rounding and gives a timing
  estimate for the cost of current scaling.
- ``--gate fp8_delayed`` compares the three-product delayed prototype
  against current tensorwise FP8 and BF16. Both FP8 arms pool mapped rows
  before each tensorwise cast. Include the matching Lignax
  checkout's ``benchmarks`` directory on PYTHONPATH. Missing observations,
  clipping and nonfinite outputs invalidate a run.
- ``--gate conv1x1`` compares eligible ConvNeXt 1×1 projections implemented
  via ``moveaxis`` and ``lignax.compute.linear`` with BF16 cuDNN convolutions.
  Stochastic backward passes use a fresh key per update and projection.

Both FP8 gates use cuDNN attention and share one donated training trajectory.
Use them for timing only. The historical ``vit_7b`` CLI name selects 40 blocks
of width 4096 with 8.06 billion parameters at 224 px.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import statistics
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lignax
import lignax.compute as lc
import numpy as np
import optax

import meristax.quantize as mxq
from meristax.core.layers import ComputeLinear, with_attention_implementation
from meristax.vision.models.convnext import convnext_base, convnext_large
from meristax.vision.models.vit import VisionTransformer, dinov2_vitl14_reg


class _ObservedLinear(eqx.Module):
    """Keep regular ComputeLinear dispatch under a per-projection scope."""

    _needs_key: ClassVar[bool] = False
    layer: ComputeLinear
    slot: int = eqx.field(static=True)

    def _call_batched(self, x, **kwargs):
        from fp8_observation import site

        with site(self.slot):
            return self.layer._call_batched(x, **kwargs)

    def __call__(self, x, **kwargs):
        return self._call_batched(x, **kwargs)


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
        del key
        layout = self.encoding.layout(
            tuple(int(d) for d in x_canon.shape),
            str(jnp.dtype(x_canon.dtype)),
            packed=False,
        )
        scale = jnp.full(layout.scale.shape, self.scale_value, dtype=layout.scale.dtype)
        codes = ctx.quantize(x_canon.astype(jnp.float32) / scale, self.encoding.format)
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
    policy: lc.Policy = eqx.field(static=True)
    require_hardware: bool = eqx.field(static=True)
    quant_key: jax.Array | None = None

    @classmethod
    def from_conv2d(
        cls,
        conv: eqx.nn.Conv2d,
        policy: lc.Policy,
        *,
        require_hardware: bool = True,
    ) -> _BenchConv1x1:
        w = conv.weight.reshape(conv.out_channels, conv.in_channels)
        b = None if conv.bias is None else conv.bias.reshape(conv.out_channels)
        return cls(
            weight=w,
            bias=b,
            policy=policy,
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
    """Checkpoint one transformer block to bound activation memory."""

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
        model = eqx.tree_at(
            lambda m: tuple(chunk.blocks for chunk in m.blocks),
            model,
            replace_fn=lambda blocks: tuple(_RematBlock(block) for block in blocks),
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
) -> tuple[eqx.Module, int]:
    count = 0

    def _is_pwconv(node: Any) -> bool:
        return (
            isinstance(node, eqx.nn.Conv2d)
            and tuple(node.kernel_size) == (1, 1)
            and node.groups == 1
            and node.in_channels >= 128
            and node.out_channels >= 128
        )

    def _convert(node: Any) -> Any:
        nonlocal count
        if _is_pwconv(node):
            count += 1
            return _BenchConv1x1.from_conv2d(
                node, policy, require_hardware=require_hardware
            )
        return node

    converted = jtu.tree_map(_convert, model, is_leaf=_is_pwconv)
    if not count:
        raise ValueError("No eligible pointwise convolutions in this model.")
    return converted, count


def _bind_conv_keys(model: eqx.Module, key: jax.Array) -> eqx.Module:
    # A key captured by the training closure lets XLA precompute random
    # bits. Each projection needs a fresh draw on every measured update.
    index = 0

    def assign(node):
        nonlocal index
        if not isinstance(node, _BenchConv1x1):
            return node
        site_key = jr.fold_in(key, index)
        index += 1
        return dataclasses.replace(node, quant_key=site_key)

    return jtu.tree_map(assign, model, is_leaf=lambda n: isinstance(n, _BenchConv1x1))


def _interleaved_benchmark(
    runners: Mapping[str, Callable[[], jax.Array]],
    *,
    warmup: int,
    steps: int,
) -> dict[str, tuple[float, float]]:
    """Run interleaved warmup + timed steps with jax.block_until_ready."""

    def validate(name, output):
        # Validate forward logits as well as scalar losses outside the timed interval.
        if not np.all(np.isfinite(jax.device_get(output))):
            raise FloatingPointError(
                f"{name} produced non-finite output or exceeded the observed range."
            )

    for _ in range(warmup):
        for name, run in runners.items():
            validate(name, jax.block_until_ready(run()))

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
            validate(name, out)
            timings_ms[name].append((t1 - t0) * 1000.0)

    summary: dict[str, tuple[float, float]] = {}
    for name, samples in timings_ms.items():
        med = statistics.median(samples)
        q1, _, q3 = statistics.quantiles(samples, n=4)
        summary[name] = (med, q3 - q1)
    return summary


def _predict(model, batch_x):
    return jax.vmap(lambda img: model(img, inference=True))(batch_x)


def _labelled_loss(model, batch_x, batch_y):
    logits = _predict(model, batch_x)
    return optax.softmax_cross_entropy_with_integer_labels(
        logits.astype(jnp.float32), batch_y
    ).mean()


def _fp8_gradients(loss, params, n_layers, *, delayed, history_len=16):
    from fp8_observation import observed_value_and_grad, seed_amax

    observe = observed_value_and_grad(loss, n_layers, shared_amax=True)
    if not delayed:
        # Keep the regular current-scale product and discard diagnostic
        # peaks at trace time. Only the delayed arm needs history.
        def current(p, _):
            (value, grads), _ = observe(p)
            return value, grads, None

        return current, None

    seed = seed_amax(loss, n_layers, params)
    history = jnp.broadcast_to(seed[..., None], (*seed.shape, history_len))

    def evaluate(p, state):
        hist, reference = state
        (value, grads), (peaks, seen, failed) = observe(p, reference=reference)
        # A clipped run cannot qualify a speedup. The recovery experiment
        # in delayed_fp8.py exercises window rejection and retries.
        valid = jnp.all(seen & jnp.isfinite(peaks) & ~failed)
        updated = jnp.concatenate((hist[..., 1:], peaks[..., None]), axis=-1)
        high = jnp.max(updated, axis=-1)
        ref = jnp.where(high > 0, high, reference)
        return jnp.where(valid, value, jnp.nan), grads, (updated, ref)

    return evaluate, (history, seed)


def _train_runner(
    model, batch_x, batch_y, *, shared=None, n_layers=0, delayed=False, quant_key=None
) -> Callable[[], jax.Array]:
    """Share a donated trajectory across ViT timing arms to fit the larger model.

    ConvNeXt variants reshape their parameters and use independent optimizers.
    Timings measure cost only, never relative quality or convergence.
    """
    params, static = eqx.partition(model, eqx.is_inexact_array)
    leaves, structure = jtu.tree_flatten(params)
    if shared is None:
        tx = optax.adamw(1e-4)
        state = [leaves, tx.init(leaves)]
        donate = ()
    else:
        tx, state = shared
        if not all(a is b for a, b in zip(leaves, state[0], strict=True)):
            raise ValueError("ViT variants must share the same parameters in order.")
        donate = (0, 1, 2)

    def loss(p, key=None):
        current = eqx.combine(structure.unflatten(p), static)
        if key is not None:
            current = _bind_conv_keys(current, key)
        return _labelled_loss(current, batch_x, batch_y)

    if n_layers:
        evaluate, aux_state = _fp8_gradients(loss, leaves, n_layers, delayed=delayed)
    else:
        aux_state = quant_key
        value_grad = jax.value_and_grad(loss)

        def evaluate(p, rng):
            rng, key = jr.split(rng) if rng is not None else (None, None)
            value, grads = value_grad(p, key)
            return value, grads, rng

    @functools.partial(jax.jit, donate_argnums=donate)
    def step(p, opt_state, aux):
        value, grads, aux = evaluate(p, aux)
        updates, opt_state = tx.update(grads, opt_state, p)
        return optax.apply_updates(p, updates), opt_state, aux, value

    def run():
        nonlocal aux_state
        state[0], state[1], aux_state, value = step(*state, aux_state)
        return value

    return run


def _tag_linears(model: eqx.Module) -> tuple[eqx.Module, int]:
    """Track all three product roles for each planned projection."""
    count = 0

    def tag(module):
        nonlocal count
        if isinstance(module, ComputeLinear):
            module = _ObservedLinear(module, count)
            count += 1
        return module

    tagged = jtu.tree_map(tag, model, is_leaf=lambda m: isinstance(m, ComputeLinear))
    if not count:
        raise ValueError("No linears to observe")
    return tagged, count


def _run_fp8_gate(args: argparse.Namespace) -> list[dict[str, Any]]:
    model = _build_vit(args.model, img_size=args.img_size, key=jr.PRNGKey(0))
    batch_x = jr.normal(
        jr.PRNGKey(1),
        (args.batch_size, 3, args.img_size, args.img_size),
        dtype=jnp.bfloat16,
    )
    batch_y = jnp.arange(args.batch_size, dtype=jnp.int32) % 1000
    plan = mxq.compute_plan(model, lc.presets.fp8_tensorwise)
    current = mxq.prepare_compute(model, plan, require_hardware=True)
    leaves = jtu.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    parameter_count = sum(x.size for x in leaves)
    tx = optax.adamw(1e-6)
    train = functools.partial(
        _train_runner,
        batch_x=batch_x,
        batch_y=batch_y,
        shared=(tx, [leaves, tx.init(leaves)]),
    )
    runners = {"bf16": train(model)}
    if args.gate == "fp8_amax":
        runners["fp8_tensorwise_current"] = train(current)
        variant = "fp8_tensorwise_fixed"
        metric = "amax_overhead_pct"
        fixed = mxq.prepare_compute(
            model, _fixed_fp8_tensorwise_policy(), require_hardware=True
        )
        runners[variant] = train(fixed)
    else:
        variant = "fp8_delayed"
        metric = "delayed_vs_current_pct"
        current, n_layers = _tag_linears(current)
        delayed, n_delayed = _tag_linears(mxq.prepare_compute(model, plan))
        if n_layers != n_delayed or n_layers != len(plan.sites):
            raise ValueError("Both FP8 arms must observe every planned projection")
        runners["fp8_tensorwise_current"] = train(current, n_layers=n_layers)
        runners[variant] = train(delayed, n_layers=n_layers, delayed=True)

    stats = _interleaved_benchmark(runners, warmup=args.warmup, steps=args.steps)
    baseline = stats["bf16"][0]
    control = stats["fp8_tensorwise_current"][0]
    candidate = stats[variant][0]
    gain_pct = 100.0 * (control - candidate) / control
    passed = gain_pct >= 5.0 and (args.gate == "fp8_amax" or candidate < baseline)
    return [
        {
            "model": f"{args.model}_{args.img_size}px_b{args.batch_size}",
            "gate": args.gate,
            "parameter_count": parameter_count,
            "planned_projections": len(plan.sites),
            "fp8_shared_mapped_amax": args.gate == "fp8_delayed",
            "policy": policy,
            "median_ms": round(med, 3),
            "iqr_ms": round(iqr, 3),
            "speedup_vs_bf16": round(baseline / med, 4),
            metric: round(gain_pct, 2),
            "verdict": "PASS" if passed else "FAIL",
        }
        for policy, (med, iqr) in stats.items()
    ]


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
    parameter_count = sum(
        x.size for x in jtu.tree_leaves(bf16_model) if eqx.is_inexact_array(x)
    )
    batch_x = jr.normal(
        jr.PRNGKey(1),
        (args.batch_size, 3, args.img_size, args.img_size),
        dtype=jnp.bfloat16,
    )
    batch_y = jnp.arange(args.batch_size, dtype=jnp.int32) % 1000

    models: dict[str, eqx.Module] = {"bf16": bf16_model}
    keys = {}
    planned_projections = 0
    for pname in policy_names:
        pol = getattr(lc.presets, pname)
        models[pname], planned_projections = _replace_conv1x1(bf16_model, pol)
        if pol.requires_key:
            keys[pname] = jr.key(2)

    records: list[dict[str, Any]] = []
    for mode in ("forward", "forward_backward"):
        if mode == "forward":
            predict = eqx.filter_jit(_predict)
            runners = {
                pname: functools.partial(predict, m, batch_x)
                for pname, m in models.items()
            }
        else:
            runners = {
                pname: _train_runner(m, batch_x, batch_y, quant_key=keys.get(pname))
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
                    "parameter_count": parameter_count,
                    "planned_projections": planned_projections,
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

    if args.warmup < 1 or args.steps < 2:
        parser.error("Use at least one warmup step and two timed steps.")
    if min(args.img_size, args.batch_size) < 1:
        parser.error("Use positive batch and image sizes.")
    if args.gate == "conv1x1":
        records = _run_conv1x1_gate(args)
    else:
        records = _run_fp8_gate(args)

    _print_table(records)
    print("\nJSON:")
    print(json.dumps(records, indent=2))
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(records, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
