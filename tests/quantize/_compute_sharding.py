"""Cross-check a two-layer FP8 MLP on a bounded data- and tensor-parallel mesh."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax.compute as lc
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

import meristax.quantize as mxq
from meristax.core.layers._apply import _apply_linear


def assert_weight_gradient_close(
    actual: jax.Array, reference: jax.Array, *, path: str, rtol: float
) -> None:
    # Per-entry absolute tolerances can accept an entirely zero gradient.
    a = np.asarray(actual, dtype=np.float32)
    b = np.asarray(reference, dtype=np.float32)
    assert a.shape == b.shape, path
    scale = np.linalg.norm(b)
    assert 0 < scale < np.inf, path
    error = np.linalg.norm(a - b) / scale
    assert error < rtol, f"{path} relative error {error:.4g}"


def assert_fp8_sharding_parity(
    block: Any,
    x: jax.Array,
    devices: Sequence[jax.Device],
    *,
    backend: Literal["emulated", "native"],
) -> None:
    # These shapes divide the batch and leave aligned projection widths on
    # every shard, including when an odd number of GPUs is available.
    dp = 2 if len(devices) >= 4 else 1
    tp = 4 if len(devices) >= 8 else 2
    devs = np.asarray(devices[: dp * tp]).reshape(dp, tp)

    plan = mxq.compute_plan(
        block, lc.presets.fp8_rowwise, min_in_features=16, min_out_features=16
    )
    reference = mxq.prepare_compute(
        block, plan, backend=backend, require_hardware=backend == "native"
    )

    def loss(model, inputs, *, manual=False):
        y = jax.vmap(lambda xi: model(xi, inference=True))(inputs)
        if manual:
            y = jax.lax.psum(y, "tp")
        value = jnp.mean(y.astype(jnp.float32) ** 2)
        return jax.lax.pmean(value, "dp") if manual else value

    value_and_grad = eqx.filter_jit(eqx.filter_value_and_grad(loss))
    ref_loss, ref_grad = value_and_grad(reference, x)

    def check(value, dw1, dw2, *, rtol=5e-2):
        np.testing.assert_allclose(float(value), float(ref_loss), rtol=2e-2, atol=1e-4)
        assert_weight_gradient_close(
            dw1, ref_grad.fc1.weight, path="fc1.weight", rtol=rtol
        )
        assert_weight_gradient_close(
            dw2, ref_grad.fc2.weight, path="fc2.weight", rtol=rtol
        )

    col = PartitionSpec("tp", None)
    row = PartitionSpec(None, "tp")
    batch = PartitionSpec("dp", None, None)

    def shard(mesh):
        return (
            jax.device_put(block.fc1.weight, NamedSharding(mesh, col)),
            jax.device_put(block.fc2.weight, NamedSharding(mesh, row)),
            jax.device_put(x, NamedSharding(mesh, batch)),
        )

    def with_weights(model, w1, w2):
        return eqx.tree_at(lambda m: (m.fc1.weight, m.fc2.weight), model, (w1, w2))

    auto = Mesh(devs, ("dp", "tp"), axis_types=(AxisType.Auto, AxisType.Auto))
    with jax.set_mesh(auto):
        w1, w2, inputs = shard(auto)
        value, grad = value_and_grad(with_weights(reference, w1, w2), inputs)
        check(value, grad.fc1.weight, grad.fc2.weight)

    explicit = Mesh(
        devs, ("dp", "tp"), axis_types=(AxisType.Explicit, AxisType.Explicit)
    )
    model = mxq.with_compute_backend(
        reference, out_feature_axis=lambda path, _: "tp" if path == "fc1" else ()
    )

    @jax.jit
    def apply(layer, inputs):
        return jax.vmap(lambda xi: _apply_linear(layer, xi, inference=True))(inputs)

    with jax.set_mesh(explicit):
        ew1, ew2, ex = shard(explicit)
        model = with_weights(model, ew1, ew2)
        y1 = apply(model.fc1, ex)
        assert jax.typeof(y1).sharding.spec == PartitionSpec("dp", None, "tp")
        y2 = apply(model.fc2, y1)
        assert jax.typeof(y2).sharding.spec == batch
        value, grad = value_and_grad(model, ex)
        check(value, grad.fc1.weight, grad.fc2.weight)

    manual = mxq.with_compute_backend(
        reference,
        shard_axes=lambda path, _: (
            lc.ShardAxes.column_parallel(tp=("tp",), dp=("dp",))
            if path == "fc1"
            else lc.ShardAxes.row_parallel(tp=("tp",), dp=("dp",))
        ),
    )
    with jax.set_mesh(auto):

        @jax.jit
        @jax.shard_map(
            mesh=auto,
            in_specs=(col, row, batch),
            out_specs=(PartitionSpec(), col, row),
        )
        def mapped(w1_local, w2_local, x_local):
            def local_loss(a, b):
                return loss(with_weights(manual, a, b), x_local, manual=True)

            value, (dw1, dw2) = jax.value_and_grad(local_loss, argnums=(0, 1))(
                w1_local, w2_local
            )
            return value, dw1, dw2

        # Shard-local FP8 maxima can change the grid used by the backward passes.
        check(*mapped(w1, w2, inputs), rtol=1e-1)
