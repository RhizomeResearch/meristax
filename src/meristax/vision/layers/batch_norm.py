"""Channel-first normalization with PyTorch running-statistics semantics."""

from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import lax
from jaxtyping import PRNGKeyArray

from meristax.core.parameters import buffer


class ChannelBatchNorm(eqx.nn.StatefulLayer):
    """Synchronized normalization over a named batch and flattened spatial axes."""

    weight: jax.Array
    bias: jax.Array
    mean_index: eqx.nn.StateIndex
    variance_index: eqx.nn.StateIndex
    count_index: eqx.nn.StateIndex
    eps: float = eqx.field(static=True)
    momentum: float = eqx.field(static=True)
    axis_name: str | tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        *,
        eps: float = 1e-5,
        momentum: float = 0.1,
        axis_name: str | tuple[str, ...] = "batch",
    ):
        if channels <= 0 or eps <= 0 or not 0 < momentum <= 1:
            raise ValueError("Invalid reference BatchNorm dimensions or options.")
        self.weight = jnp.ones((channels,), dtype=jnp.float32)
        self.bias = jnp.zeros((channels,), dtype=jnp.float32)
        self.mean_index = eqx.nn.StateIndex(jnp.zeros((channels,), dtype=jnp.float32))
        self.variance_index = eqx.nn.StateIndex(
            jnp.ones((channels,), dtype=jnp.float32)
        )
        self.count_index = eqx.nn.StateIndex(jnp.asarray(0, dtype=jnp.int32))
        self.eps = eps
        self.momentum = momentum
        names = (axis_name,) if isinstance(axis_name, str) else axis_name
        if (
            not isinstance(names, tuple)
            or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                "BatchNorm axis_name requires nonempty distinct axis names."
            )
        self.axis_name = axis_name

    def __call__(
        self,
        x: jax.Array,
        state: eqx.nn.State,
        *,
        inference: bool,
        example_valid: bool | jax.Array = True,
        token_valid: jax.Array | None = None,
    ) -> tuple[jax.Array, eqx.nn.State]:
        if x.ndim != 2 or x.shape[0] != self.weight.shape[0]:
            raise ValueError("Channel BatchNorm expects (channels, tokens).")
        valid = jnp.asarray(example_valid)
        if valid.shape != () or valid.dtype != jnp.bool_:
            raise ValueError("BatchNorm example_valid must be a boolean scalar.")
        if token_valid is not None:
            if token_valid.shape != (x.shape[1],) or token_valid.dtype != jnp.bool_:
                raise ValueError("Expected one boolean per BatchNorm token.")
            valid = valid & token_valid
        value = jnp.where(valid, x, 0).astype(jnp.float32)
        if inference:
            mean = state.get(self.mean_index)
            variance = state.get(self.variance_index)
        else:
            local_sum = jnp.sum(value, axis=1)
            if token_valid is not None:
                count, total = lax.psum(
                    (valid.sum(dtype=jnp.float32), local_sum), self.axis_name
                )
            elif example_valid is True:
                observations = x.shape[1] * lax.axis_size(self.axis_name)
                if observations < 2:
                    raise ValueError("BatchNorm requires at least two observations.")
                count = jnp.asarray(observations, dtype=jnp.float32)
                total = lax.psum(local_sum, self.axis_name)
            else:
                count, total = lax.psum(
                    (valid.astype(jnp.float32) * x.shape[1], local_sum), self.axis_name
                )
                count = eqx.error_if(
                    count,
                    count == 1,
                    "BatchNorm requires at least two valid observations.",
                )
            denominator = jnp.maximum(count, 1)
            mean = total / denominator
            centered = jnp.where(valid, value - mean[:, None], 0)
            variance = (
                lax.psum(jnp.sum(jnp.square(centered), axis=1), self.axis_name)
                / denominator
            )
            unbiased = variance * count / jnp.maximum(count - 1, 1)
            old_mean = state.get(self.mean_index)
            old_variance = state.get(self.variance_index)
            if token_valid is not None:
                # The sparse pose head uses running moments for a single person.
                count = jnp.where(count > 1, count, 0)
                mean = jnp.where(count > 0, mean, old_mean)
                variance = jnp.where(count > 0, variance, old_variance)
            mean_update = (1 - self.momentum) * old_mean + self.momentum * mean
            variance_update = (
                1 - self.momentum
            ) * old_variance + self.momentum * unbiased
            state = state.set(
                self.mean_index, jnp.where(count > 0, mean_update, old_mean)
            )
            state = state.set(
                self.variance_index, jnp.where(count > 0, variance_update, old_variance)
            )
            state = state.set(
                self.count_index,
                state.get(self.count_index) + (count > 0).astype(jnp.int32),
            )
        normalized = (value - mean[:, None]) * lax.rsqrt(variance[:, None] + self.eps)
        return jnp.where(
            valid, normalized * self.weight[:, None] + self.bias[:, None], 0
        ).astype(x.dtype), state


class FrozenBatchNorm(eqx.Module):
    """Fixed statistics with trainable affine parameters."""

    weight: jax.Array
    bias: jax.Array
    running_mean: jax.Array = buffer()
    running_var: jax.Array = buffer()
    num_batches_tracked: jax.Array = buffer()
    eps: float = eqx.field(static=True)
    momentum: float = eqx.field(static=True)

    def __init__(self, channels, *, eps=1e-5, momentum=0.1):
        if channels <= 0 or eps <= 0 or not 0 < momentum <= 1:
            raise ValueError("Invalid BatchNorm dimensions or options.")
        self.weight = jnp.ones(channels)
        self.bias = jnp.zeros(channels)
        self.running_mean = jnp.zeros(channels)
        self.running_var = jnp.ones(channels)
        self.num_batches_tracked = jnp.array(0, jnp.int32)
        self.eps = eps
        self.momentum = momentum

    def affine(self):
        dtype = jnp.result_type(self.weight, self.running_var, jnp.float32)
        variance = lax.stop_gradient(self.running_var).astype(dtype)
        scale = self.weight.astype(dtype) * lax.rsqrt(variance + self.eps)
        return scale, self.bias - lax.stop_gradient(self.running_mean) * scale

    def __call__(self, x):
        scale, bias = self.affine()
        shape = (-1,) + (1,) * (x.ndim - 1)
        return (
            x.astype(jnp.result_type(x, jnp.float32)) * scale.reshape(shape)
            + bias.reshape(shape)
        ).astype(x.dtype)


@dataclass
class BatchNormCall:
    """Local to one forward pass. Only the resulting Equinox state crosses JAX transforms."""

    state: eqx.nn.State | None = None
    inference: bool = True

    def apply(self, bn, x, *, token_valid=None):
        if isinstance(bn, FrozenBatchNorm):
            return bn(x)
        if self.state is None:
            raise ValueError(
                "Pass the BatchNorm state returned by with_batch_norm_state."
            )
        y, self.state = bn(
            x.reshape(x.shape[0], -1),
            self.state,
            inference=self.inference,
            token_valid=token_valid,
        )
        return y.reshape(x.shape)


def with_batch_norm_state(model, *, axis_name="batch"):
    """Return a model and independent running statistics for named-axis training."""

    def convert(bn):
        if not isinstance(bn, FrozenBatchNorm):
            return bn
        layer = ChannelBatchNorm(
            len(bn.weight), eps=bn.eps, momentum=bn.momentum, axis_name=axis_name
        )
        return eqx.tree_at(
            lambda m: (m.weight, m.bias, m.mean_index, m.variance_index, m.count_index),
            layer,
            (
                bn.weight,
                bn.bias,
                eqx.nn.StateIndex(bn.running_mean.astype(jnp.float32)),
                eqx.nn.StateIndex(bn.running_var.astype(jnp.float32)),
                eqx.nn.StateIndex(bn.num_batches_tracked),
            ),
        )

    return eqx.nn.make_with_state(
        lambda: jax.tree.map(
            convert, model, is_leaf=lambda m: isinstance(m, FrozenBatchNorm)
        )
    )()


def freeze_batch_norm(model, state):
    """Bind the latest statistics back into the original stateless model layout."""

    def convert(bn):
        if not isinstance(bn, ChannelBatchNorm):
            return bn
        layer = FrozenBatchNorm(len(bn.weight), eps=bn.eps, momentum=bn.momentum)
        return eqx.tree_at(
            lambda m: (
                m.weight,
                m.bias,
                m.running_mean,
                m.running_var,
                m.num_batches_tracked,
            ),
            layer,
            (
                bn.weight,
                bn.bias,
                state.get(bn.mean_index),
                state.get(bn.variance_index),
                state.get(bn.count_index),
            ),
        )

    return jax.tree.map(
        convert, model, is_leaf=lambda m: isinstance(m, ChannelBatchNorm)
    )


class ConvBatchNorm(eqx.Module):
    """Convolution, optionally folded batch normalization, and activation."""

    conv: eqx.nn.Conv2d
    bn: FrozenBatchNorm | ChannelBatchNorm | None
    act: str = eqx.field(static=True)

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=1,
        *,
        key,
        stride=1,
        groups=1,
        act="silu",
        eps=1e-3,
        momentum=0.03,
    ):
        if act not in ("silu", "relu", "identity"):
            raise ValueError("Expected a silu, relu or identity activation.")
        self.conv = eqx.nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            groups=groups,
            use_bias=False,
            key=key,
        )
        if act == "relu":
            # Equinox initializes uniformly with bound 1/sqrt(fan_in).
            # Use Kaiming uniform for deep ReLU stacks with frozen statistics.
            self.conv = eqx.tree_at(
                lambda c: c.weight, self.conv, self.conv.weight * 6**0.5
            )
        self.bn = FrozenBatchNorm(out_channels, eps=eps, momentum=momentum)
        self.act = act

    def __call__(self, x: jax.Array, call: BatchNormCall | None = None) -> jax.Array:
        if call is None:
            call = BatchNormCall()
        x = self.conv(x)
        if self.bn is not None:
            x = call.apply(self.bn, x)
        if self.act == "relu":
            return jax.nn.relu(x)
        if self.act == "silu":
            return jax.nn.silu(x)
        return x


def fuse_batch_norm(model):
    """Fold frozen statistics into convolution kernels for inference only."""

    def fuse(block):
        if not isinstance(block, ConvBatchNorm) or block.bn is None:
            return block
        if not isinstance(block.bn, FrozenBatchNorm):
            raise ValueError("Call freeze_batch_norm before fusion.")
        scale, bias = block.bn.affine()
        w = block.conv.weight
        conv = eqx.tree_at(
            lambda c: (c.weight, c.bias),
            block.conv,
            (
                (w * scale[:, None, None, None]).astype(w.dtype),
                bias[:, None, None].astype(w.dtype),
            ),
            is_leaf=lambda x: x is None,
        )
        object.__setattr__(conv, "use_bias", True)
        return eqx.tree_at(lambda b: (b.conv, b.bn), block, (conv, None))

    return jax.tree.map(fuse, model, is_leaf=lambda m: isinstance(m, ConvBatchNorm))


class SeparableConv(eqx.Module):
    """Depthwise 3×3 and pointwise 1×1 projections, each with BatchNorm and SiLU."""

    dw: ConvBatchNorm
    pw: ConvBatchNorm

    def __init__(
        self, in_channels: int, out_channels: int, *, stride: int = 1, key: PRNGKeyArray
    ):
        a, b = jax.random.split(key)
        self.dw = ConvBatchNorm(
            in_channels, in_channels, 3, stride=stride, groups=in_channels, key=a
        )
        self.pw = ConvBatchNorm(in_channels, out_channels, key=b)

    def __call__(self, x: jax.Array, call: BatchNormCall | None = None) -> jax.Array:
        return self.pw(self.dw(x, call), call)


def make_conv3x3(
    in_channels: int, out_channels: int, *, separable: bool, key: PRNGKeyArray
) -> ConvBatchNorm | SeparableConv:
    """Build a dense or depthwise-separable 3×3 block with BatchNorm and SiLU."""
    if separable:
        return SeparableConv(in_channels, out_channels, key=key)
    return ConvBatchNorm(in_channels, out_channels, 3, key=key)
