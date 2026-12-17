"""GPU qualification tests for low-precision hardware compute layers (Ada, Hopper, Blackwell)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lignax
import lignax.compute as lc
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.core.layers import ComputeLinear
from meristax.core.layers._apply import _apply_linear, _apply_module_last_dim

from ._compute_sharding import assert_fp8_sharding_parity, assert_weight_gradient_close


def _cuda_devices() -> list[jax.Device]:
    try:
        return list(jax.devices("cuda"))
    except RuntimeError:
        try:
            return list(jax.devices("gpu"))
        except RuntimeError:
            return []


_GPU_DEVICES = _cuda_devices()

pytestmark = pytest.mark.skipif(
    not _GPU_DEVICES,
    reason="CUDA GPU required for low-precision compute hardware qualification",
)


def _gpu_caps() -> lc.Capabilities:
    return lc.capabilities(_GPU_DEVICES[0])


class _MLPBlock(eqx.Module):
    fc1: eqx.nn.Linear | ComputeLinear | mxft.DoRALinear
    fc2: eqx.nn.Linear | ComputeLinear | mxft.DoRALinear

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        h = _apply_module_last_dim(self.fc1, x, key=key, inference=inference, site=0)
        h = jax.nn.gelu(h)
        return _apply_module_last_dim(self.fc2, h, key=key, inference=inference, site=1)


class _MLPStack(eqx.Module):
    blocks: tuple[_MLPBlock, ...]

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        for blk in self.blocks:
            x = x + blk(x, key=key, inference=inference)
        return x


def _make_bf16_linear(
    in_features: int,
    out_features: int,
    *,
    use_bias: bool = True,
    seed: int = 0,
) -> eqx.nn.Linear:
    lin = eqx.nn.Linear(
        in_features, out_features, use_bias=use_bias, key=jr.PRNGKey(seed)
    )
    w = lin.weight.astype(jnp.bfloat16)
    b = None if lin.bias is None else lin.bias.astype(jnp.bfloat16)
    return eqx.tree_at(
        lambda m: (m.weight, m.bias),
        lin,
        (w, b),
        is_leaf=lambda x: x is None,
    )


def _make_stack(
    depth: int, dim: int, *, use_bias: bool = True, seed: int = 0
) -> _MLPStack:
    blocks = tuple(
        _MLPBlock(
            fc1=_make_bf16_linear(dim, dim, use_bias=use_bias, seed=seed + 2 * i),
            fc2=_make_bf16_linear(dim, dim, use_bias=use_bias, seed=seed + 2 * i + 1),
        )
        for i in range(depth)
    )
    return _MLPStack(blocks=blocks)


@eqx.filter_jit
def _stack_val_and_grad(model: _MLPStack, x: jax.Array):
    def _loss(m: _MLPStack) -> jax.Array:
        ys = jax.vmap(lambda xi: m(xi, inference=True))(x)
        return jnp.mean(ys.astype(jnp.float32) ** 2)

    return eqx.filter_value_and_grad(_loss)(model)


def _assert_weight_gradients_close(
    native: _MLPStack, emulated: _MLPStack, *, rtol: float
) -> None:
    for i, (actual, reference) in enumerate(
        zip(native.blocks, emulated.blocks, strict=True)
    ):
        for name in ("fc1", "fc2"):
            assert_weight_gradient_close(
                getattr(actual, name).weight,
                getattr(reference, name).weight,
                path=f"blocks.{i}.{name}.weight",
                rtol=rtol,
            )


@pytest.mark.parametrize("policy_name", ["fp8_rowwise", "fp8_tensorwise"])
def test_gpu_fp8_native_vs_emulated_parity_and_one_row_accuracy(
    policy_name: str,
) -> None:
    caps = _gpu_caps()
    if not caps.native_fp8:
        pytest.skip(f"Device {caps.device_kind} lacks native FP8 support")

    policy = getattr(lc.presets, policy_name)
    stack = _make_stack(depth=2, dim=256, seed=10)
    plan = mxq.compute_plan(stack, policy, min_in_features=64, min_out_features=64)
    m_nat = mxq.prepare_compute(stack, plan, backend="native", require_hardware=True)
    m_emu = mxq.prepare_compute(stack, plan, backend="emulated")

    # Standard coalesced batch (B=4, T=32, D=256)
    x_batch = jr.normal(jr.PRNGKey(11), (4, 32, 256), dtype=jnp.bfloat16)

    val_nat, g_nat = _stack_val_and_grad(m_nat, x_batch)
    val_emu, g_emu = _stack_val_and_grad(m_emu, x_batch)
    np.testing.assert_allclose(float(val_nat), float(val_emu), rtol=2e-2, atol=2e-2)
    _assert_weight_gradients_close(g_nat, g_emu, rtol=5e-2)

    # 1-row FP8 accuracy check (exercises lignax 1-row xla_fp8 barrier on jax==0.11.2+)
    x_one_row = jr.normal(jr.PRNGKey(12), (1, 256), dtype=jnp.bfloat16)
    y_nat_1 = jax.jit(lambda m: m.blocks[0].fc1(x_one_row))(m_nat)
    y_emu_1 = jax.jit(lambda m: m.blocks[0].fc1(x_one_row))(m_emu)
    np.testing.assert_allclose(
        np.asarray(y_nat_1, dtype=np.float32),
        np.asarray(y_emu_1, dtype=np.float32),
        rtol=5e-2,
        atol=5e-2,
    )


@pytest.mark.parametrize(
    ("policy_name", "cap_attr"),
    [
        ("mxfp8", "native_scaled_matmul_mxfp8"),
        ("mxfp8_hybrid", "native_scaled_matmul_mxfp8"),
        ("nvfp4", "native_scaled_matmul_nvfp4"),
        ("mxfp4", "native_scaled_matmul_mxfp4"),
        ("nvfp4_four_over_six", "native_scaled_matmul_nvfp4"),
        ("nvfp4_quartet_ii", "native_scaled_matmul_nvfp4"),
    ],
)
def test_gpu_blackwell_block_scaled_native_vs_emulated_parity(
    policy_name: str, cap_attr: str
) -> None:
    caps = _gpu_caps()
    if not getattr(caps, cap_attr, False):
        pytest.skip(f"Device {caps.device_kind} lacks {cap_attr}")

    policy = getattr(lc.presets, policy_name)
    stack = _make_stack(depth=2, dim=256, seed=20)
    plan = mxq.compute_plan(stack, policy, min_in_features=64, min_out_features=64)
    m_nat = mxq.bind_compute_keys(
        mxq.prepare_compute(stack, plan, backend="native", require_hardware=True),
        jr.PRNGKey(21),
    )
    m_emu = mxq.bind_compute_keys(
        mxq.prepare_compute(stack, plan, backend="emulated"),
        jr.PRNGKey(21),
    )
    x_batch = jr.normal(jr.PRNGKey(22), (4, 32, 256), dtype=jnp.bfloat16)

    val_nat, g_nat = _stack_val_and_grad(m_nat, x_batch)
    val_emu, g_emu = _stack_val_and_grad(m_emu, x_batch)
    assert jnp.isfinite(val_nat) and jnp.isfinite(val_emu)
    # Tighter tolerance for deterministic mxfp8; looser for stochastic 4-bit formats
    tol = 5e-2 if policy_name.startswith("mxfp8") else 1.5e-1
    np.testing.assert_allclose(float(val_nat), float(val_emu), rtol=tol, atol=tol)
    _assert_weight_gradients_close(g_nat, g_emu, rtol=tol)


def test_gpu_blackwell_qarray_qdora_and_explicit_auto_axes_scaled_matmul() -> None:
    caps = _gpu_caps()
    if not caps.native_scaled_matmul_nvfp4:
        pytest.skip(f"Device {caps.device_kind} lacks native NVFP4 scaled_matmul")

    # 1) Frozen QArray NVFP4 DoRALinear forward + backward with require_hardware=True
    lin = _make_bf16_linear(256, 256, use_bias=True, seed=30)
    q_w = lignax.quantize(
        lin.weight, lignax.presets.nvfp4_2d, compute_dtype=jnp.bfloat16
    )
    q_comp = ComputeLinear(
        q_w,
        lin.bias,
        policy=lc.presets.nvfp4,
        backend="native",
        require_hardware=True,
    )
    qdora = mxft.DoRALinear(
        q_comp,
        rank=8,
        alpha=16.0,
        scaling="alpha_over_r",
        dropout=0.0,
        eps=1e-6,
        norm_impl="factored",
        train_base=False,
        mergeable=True,
        key=jr.PRNGKey(31),
    )
    qdora = mxq.bind_compute_keys(qdora, jr.PRNGKey(32))
    x = jr.normal(jr.PRNGKey(33), (32, 256), dtype=jnp.bfloat16)

    diff, static = eqx.partition(
        qdora,
        eqx.tree_at(
            lambda m: (m.lora_A, m.lora_B, m.magnitude),
            jtu.tree_map(lambda _: False, qdora),
            (True, True, True),
        ),
    )

    @jax.jit
    def _step(d):
        def _loss(p):
            m = eqx.combine(p, static)
            return jnp.mean(
                _apply_module_last_dim(m, x, inference=True).astype(jnp.float32) ** 2
            )

        return jax.value_and_grad(_loss)(d)

    val, grads = _step(diff)
    assert jnp.isfinite(val)
    # The zero-initialized B blocks the first gradient to A.
    np.testing.assert_array_equal(grads.lora_A, 0)
    for grad in (grads.lora_B, grads.magnitude):
        assert jnp.all(jnp.isfinite(grad)) and jnp.any(grad != 0)

    # 2) AxisType.Explicit + auto_axes + scaled_matmul on Blackwell (Open Question 1)
    mesh = Mesh(
        np.array(_GPU_DEVICES[:1]).reshape(1, 1),
        ("dp", "tp"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    with jax.set_mesh(mesh):
        col_comp = ComputeLinear.from_linear(
            lin,
            lc.presets.nvfp4,
            backend="native",
            require_hardware=True,
            out_feature_axis="tp",
        )
        col_comp = mxq.bind_compute_keys(col_comp, jr.PRNGKey(34))
        w_sharded = jax.device_put(
            col_comp.weight, NamedSharding(mesh, PartitionSpec("tp", None))
        )
        b_sharded = jax.device_put(
            col_comp.bias, NamedSharding(mesh, PartitionSpec("tp"))
        )
        col_comp = eqx.tree_at(
            lambda m: (m.weight, m.bias), col_comp, (w_sharded, b_sharded)
        )
        x_sharded = jax.device_put(
            jr.normal(jr.PRNGKey(35), (4, 32, 256), dtype=jnp.bfloat16),
            NamedSharding(mesh, PartitionSpec("dp", None, None)),
        )

        def _explicit_loss(m: ComputeLinear, inp: jax.Array) -> jax.Array:
            y = jax.vmap(lambda xi: _apply_linear(m, xi, inference=True))(inp)
            return jnp.mean(y.astype(jnp.float32) ** 2)

        val_exp, grad_exp = eqx.filter_jit(eqx.filter_value_and_grad(_explicit_loss))(
            col_comp, x_sharded
        )
        assert jnp.isfinite(val_exp)
        assert bool(jnp.all(jnp.isfinite(grad_exp.weight)))


def test_gpu_compiled_memory_analysis_coalesced_wgrad_and_qdora_remat() -> None:
    caps = _gpu_caps()
    if not caps.native_fp8:
        pytest.skip(f"Device {caps.device_kind} lacks native FP8 support")

    # 1) Coalesced grad(vmap) avoids (B, N, K) FP32 wgrad temp buffer blowup
    dim = 1024
    depth = 4
    stack = _make_stack(depth=depth, dim=dim, use_bias=False, seed=40)
    plan = mxq.compute_plan(
        stack, lc.presets.fp8_rowwise, min_in_features=64, min_out_features=64
    )
    m_coal = mxq.prepare_compute(
        stack, plan, backend="native", require_hardware=True, vmap_axes="coalesce"
    )
    m_indep = mxq.prepare_compute(
        stack, plan, backend="native", require_hardware=True, vmap_axes="independent"
    )
    x_batch = jr.normal(jr.PRNGKey(41), (16, 64, dim), dtype=jnp.bfloat16)

    def _compiled_temp_bytes(m: _MLPStack) -> int:
        params, static = eqx.partition(m, eqx.is_inexact_array)

        def _loss(p, x: jax.Array) -> jax.Array:
            model = eqx.combine(p, static)
            ys = jax.vmap(lambda xi: model(xi, inference=True))(x)
            return jnp.mean(ys.astype(jnp.float32) ** 2)

        compiled = jax.jit(jax.value_and_grad(_loss)).lower(params, x_batch).compile()
        mem = compiled.memory_analysis()
        assert mem is not None
        return int(mem.temp_size_in_bytes)

    temp_coal = _compiled_temp_bytes(m_coal)
    temp_indep = _compiled_temp_bytes(m_indep)
    # Uncoalesced (B=16, 1024, 1024) fp32 wgrad buffer is >= 64 MiB per layer;
    # coalesced temp footprint must be substantially smaller.
    assert temp_coal < temp_indep

    # 2) Multi-layer QDoRA stack retains zero cross-layer dequantized (dim, dim) weights:
    # compare depth=2 vs depth=8 with all frozen QArrays passed as runtime JIT arguments
    # (matching eqx.filter_jit) and using native hardware compute on the active GPU tier.
    q_dim = 1024
    use_nvfp4_native = bool(caps.native_scaled_matmul_nvfp4)
    q_policy = lc.presets.nvfp4 if use_nvfp4_native else lc.presets.fp8_tensorwise
    assert isinstance(q_policy.fprop, lc.GemmSpec)
    q_spec = q_policy.fprop.rhs.spec

    def _qdora_temp_bytes(n_blocks: int) -> int:
        q_blocks = []
        for i in range(n_blocks):
            l1 = _make_bf16_linear(q_dim, q_dim, use_bias=False, seed=50 + 2 * i)
            l2 = _make_bf16_linear(q_dim, q_dim, use_bias=False, seed=50 + 2 * i + 1)
            q1 = ComputeLinear(
                lignax.quantize(l1.weight, q_spec, compute_dtype=jnp.bfloat16),
                None,
                policy=q_policy,
                backend="native",
                require_hardware=True,
            )
            q2 = ComputeLinear(
                lignax.quantize(l2.weight, q_spec, compute_dtype=jnp.bfloat16),
                None,
                policy=q_policy,
                backend="native",
                require_hardware=True,
            )
            d1 = mxft.DoRALinear(
                q1,
                rank=8,
                alpha=16.0,
                scaling="alpha_over_r",
                dropout=0.0,
                eps=1e-6,
                norm_impl="factored",
                train_base=False,
                mergeable=True,
                key=jr.PRNGKey(60 + 2 * i),
            )
            d2 = mxft.DoRALinear(
                q2,
                rank=8,
                alpha=16.0,
                scaling="alpha_over_r",
                dropout=0.0,
                eps=1e-6,
                norm_impl="factored",
                train_base=False,
                mergeable=True,
                key=jr.PRNGKey(60 + 2 * i + 1),
            )
            q_blocks.append(_MLPBlock(fc1=d1, fc2=d2))
        q_stack = mxq.bind_compute_keys(
            _MLPStack(blocks=tuple(q_blocks)), jr.PRNGKey(70)
        )
        trainable_mask = jtu.tree_map(lambda _: False, q_stack)
        for i in range(n_blocks):
            trainable_mask = eqx.tree_at(
                lambda m, idx=i: (
                    m.blocks[idx].fc1.lora_A,
                    m.blocks[idx].fc1.lora_B,
                    m.blocks[idx].fc1.magnitude,
                    m.blocks[idx].fc2.lora_A,
                    m.blocks[idx].fc2.lora_B,
                    m.blocks[idx].fc2.magnitude,
                ),
                trainable_mask,
                (True, True, True, True, True, True),
            )
        all_arrays, static_meta = eqx.partition(q_stack, eqx.is_array)
        diff_q, frozen_q = eqx.partition(all_arrays, trainable_mask)
        x_q = jr.normal(jr.PRNGKey(71), (32, q_dim), dtype=jnp.bfloat16)

        def _qdora_loss(d, f, inp):
            m = eqx.combine(d, f, static_meta)
            return jnp.mean(m(inp, inference=True).astype(jnp.float32) ** 2)

        q_compiled = (
            jax.jit(jax.value_and_grad(_qdora_loss))
            .lower(diff_q, frozen_q, x_q)
            .compile()
        )
        q_mem = q_compiled.memory_analysis()
        assert q_mem is not None
        return int(q_mem.temp_size_in_bytes)

    temp_d2 = _qdora_temp_bytes(2)
    temp_d8 = _qdora_temp_bytes(8)
    # 12 extra linear layers = 24 MiB of BF16 weights (48 MiB FP32) if retained across layers.
    extra_bf16_weight_bytes = 12 * q_dim * q_dim * 2
    assert (temp_d8 - temp_d2) < extra_bf16_weight_bytes // 2


def test_gpu_multidevice_gspmd_and_shard_map_parity() -> None:
    if len(_GPU_DEVICES) < 2:
        pytest.skip("Multi-GPU parity test requires >= 2 CUDA GPUs")
    caps = _gpu_caps()
    if not caps.native_fp8:
        pytest.skip(f"Device {caps.device_kind} lacks native FP8 support")

    dim = 256
    block = _MLPBlock(
        fc1=_make_bf16_linear(dim, dim, use_bias=False, seed=80),
        fc2=_make_bf16_linear(dim, dim, use_bias=False, seed=81),
    )
    x = jr.normal(jr.PRNGKey(82), (4, 32, dim), dtype=jnp.bfloat16)
    assert_fp8_sharding_parity(block, x, _GPU_DEVICES, backend="native")
