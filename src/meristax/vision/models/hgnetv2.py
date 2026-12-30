"""Hierarchical group networks with native stride 4, 8, 16 and 32 features."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PRNGKeyArray

from meristax.core._prng import split_for_mode
from meristax.core.intermediates import intermediate_indices
from meristax.core.parameters import buffer
from meristax.vision.layers.batch_norm import BatchNormCall, ConvBatchNorm

__all__ = ["HGNetV2"]

# Stem widths, stage inner and output channels, block counts, layers per block.
_CONFIGS = {
    "b0": ((16, 16), (16, 32, 64, 128), (64, 256, 512, 1024), (1, 1, 2, 1), 3),
    "b1": ((24, 32), (32, 48, 96, 192), (64, 256, 512, 1024), (1, 1, 2, 1), 3),
    "b2": ((24, 32), (32, 64, 128, 256), (96, 384, 768, 1536), (1, 1, 3, 1), 4),
    "b4": ((32, 48), (48, 96, 192, 384), (128, 512, 1024, 2048), (1, 1, 3, 1), 6),
    "b5": ((32, 64), (64, 128, 256, 512), (128, 512, 1024, 2048), (1, 2, 5, 2), 6),
}


class _AnnealedConv(ConvBatchNorm):
    """Residual LAB bias retained by the Objects365 pretraining checkpoints."""

    alpha: jax.Array = buffer()
    bias: jax.Array = buffer()

    def __init__(self, layer):
        self.conv = layer.conv
        self.bn = layer.bn
        self.act = layer.act
        self.bias = jnp.zeros(())
        self.alpha = jnp.zeros(())

    def __call__(self, x, call=None):
        y = super().__call__(x, call)
        return y + jax.lax.stop_gradient(self.bias * self.alpha).astype(y.dtype)


def with_annealed_bias(backbone):
    def convert(layer):
        if (
            isinstance(layer, ConvBatchNorm)
            and layer.act == "relu"
            and layer.bn.eps == 1e-5
        ):
            return _AnnealedConv(layer)
        return layer

    return jax.tree.map(
        convert, backbone, is_leaf=lambda m: isinstance(m, ConvBatchNorm)
    )


def _conv(in_channels, out_channels, k, key, *, act=True, **kw):
    return ConvBatchNorm(
        in_channels,
        out_channels,
        k,
        key=key,
        act="relu" if act else "identity",
        eps=1e-5,
        momentum=0.1,
        **kw,
    )


class _Stem(eqx.Module):
    stem1: ConvBatchNorm
    stem2a: ConvBatchNorm
    stem2b: ConvBatchNorm
    stem3: ConvBatchNorm
    stem4: ConvBatchNorm

    def __init__(self, mid_channels, out_channels, *, key):
        a, b, c, d, e = jr.split(key, 5)
        self.stem1 = _conv(3, mid_channels, 3, a, stride=2)
        self.stem2a = _conv(mid_channels, mid_channels // 2, 2, b)
        self.stem2b = _conv(mid_channels // 2, mid_channels, 2, c)
        self.stem3 = _conv(2 * mid_channels, mid_channels, 3, d, stride=2)
        self.stem4 = _conv(mid_channels, out_channels, 1, e)

    def __call__(self, x, call):
        x = self.stem1(x, call)
        pad = ((0, 0), (0, 1), (0, 1))
        pooled = eqx.nn.MaxPool2d(2, stride=1)(
            jnp.pad(x, pad, constant_values=-jnp.inf)
        )
        y = self.stem2a(jnp.pad(x, pad), call)
        y = self.stem2b(jnp.pad(y, pad), call)
        return self.stem4(self.stem3(jnp.concatenate((pooled, y)), call), call)


class _FastStem(eqx.Module):
    c1: ConvBatchNorm
    c2: ConvBatchNorm

    def __init__(self, out_channels, *, key):
        a, b = jr.split(key)
        self.c1 = ConvBatchNorm(3, 24, 3, stride=2, act="relu", key=a)
        self.c2 = ConvBatchNorm(24, out_channels, 3, stride=2, act="relu", key=b)

    def __call__(self, x, call):
        return self.c2(self.c1(x, call), call)


class _LightConv(eqx.Module):
    conv1: ConvBatchNorm
    conv2: ConvBatchNorm

    def __init__(self, in_channels, out_channels, *, key):
        a, b = jr.split(key)
        self.conv1 = _conv(in_channels, out_channels, 1, a, act=False)
        self.conv2 = _conv(out_channels, out_channels, 5, b, groups=out_channels)

    def __call__(self, x, call):
        return self.conv2(self.conv1(x, call), call)


class _HGBlock(eqx.Module):
    layers: tuple
    aggregation: tuple
    drop: float = eqx.field(static=True)

    def __init__(
        self, in_channels, mid_channels, out_channels, depth, light, drop, *, key
    ):
        a, b, *keys = jr.split(key, depth + 2)
        self.layers = tuple(
            _LightConv(mid_channels if j else in_channels, mid_channels, key=k)
            if light
            else _conv(mid_channels if j else in_channels, mid_channels, 3, k)
            for j, k in enumerate(keys)
        )
        self.aggregation = (
            _conv(in_channels + depth * mid_channels, out_channels // 2, 1, a),
            _conv(out_channels // 2, out_channels, 1, b),
        )
        self.drop = drop

    def __call__(self, x, call):
        parts = [x]
        for layer in self.layers:
            parts.append(layer(parts[-1], call))
        a, b = self.aggregation
        return b(a(jnp.concatenate(parts), call), call)


class _HGStage(eqx.Module):
    downsample: ConvBatchNorm | None
    blocks: tuple[_HGBlock, ...]

    def __init__(
        self, in_channels, mid_channels, out_channels, depth, level, rates, *, key
    ):
        k, *keys = jr.split(key, len(rates) + 1)
        self.downsample = (
            _conv(
                in_channels, in_channels, 3, k, act=False, stride=2, groups=in_channels
            )
            if level
            else None
        )
        self.blocks = tuple(
            _HGBlock(
                out_channels if j else in_channels,
                mid_channels,
                out_channels,
                depth,
                level >= 2,
                rates[j],
                key=key,
            )
            for j, key in enumerate(keys)
        )

    def __call__(self, x, call, key):
        if self.downsample is not None:
            x = self.downsample(x, call)
        for j, (block, k) in enumerate(
            zip(
                self.blocks,
                split_for_mode(key, len(self.blocks), inference=call.inference),
            )
        ):
            y = block(x, call)
            if j and block.drop and not call.inference:
                y = jnp.where(jr.bernoulli(k, 1 - block.drop), y / (1 - block.drop), 0)
            x = x + y if j else y
        return x


def _stage(stage, x, state, key, inference):
    call = BatchNormCall(state, inference)
    return stage(x, call, key), call.state


class HGNetV2(eqx.Module):
    """HGNetV2 backbone with optional fast stem and no learnable affine blocks."""

    stem: _Stem | _FastStem
    stages: tuple[_HGStage, ...]
    channels: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self,
        size: str = "b0",
        *,
        fast_stem: bool = False,
        drop_path_rate: float = 0.0,
        key: PRNGKeyArray,
    ):
        if size not in _CONFIGS:
            raise ValueError(
                f"Unknown HGNetV2 size {size!r}. Expected one of {tuple(_CONFIGS)}."
            )
        if not 0 <= drop_path_rate < 1:
            raise ValueError("drop_path_rate must be in [0, 1).")
        stem, mid, out, counts, depth = _CONFIGS[size]
        k, *keys = jr.split(key, 5)
        self.stem = _FastStem(stem[1], key=k) if fast_stem else _Stem(*stem, key=k)
        self.channels = out
        stages = []
        for j, n in enumerate(counts):
            rates = [
                drop_path_rate * (sum(counts[:j]) + i) / (sum(counts) - 1)
                for i in range(n)
            ]
            stages.append(
                _HGStage(
                    out[j - 1] if j else stem[1],
                    mid[j],
                    out[j],
                    depth,
                    j,
                    rates,
                    key=keys[j],
                )
            )
        self.stages = tuple(stages)

    def intermediate_features(
        self,
        x,
        state=None,
        *,
        key: PRNGKeyArray | None = None,
        inference=True,
        indices=None,
        n_last_blocks=None,
        checkpoint=False,
    ):
        wanted = intermediate_indices(4, indices=indices, n_last_blocks=n_last_blocks)
        call = BatchNormCall(state, inference)
        x = self.stem(x, call)
        outputs = []
        run = eqx.filter_checkpoint(_stage) if checkpoint else _stage
        for i, (stage, k) in enumerate(
            zip(self.stages, split_for_mode(key, 4, inference=inference), strict=True)
        ):
            x, call.state = run(stage, x, call.state, k, inference)
            if i in wanted:
                outputs.append(x)
        return tuple(outputs) if state is None else (tuple(outputs), call.state)

    def features(
        self,
        x,
        state=None,
        *,
        key: PRNGKeyArray | None = None,
        inference=True,
        checkpoint=False,
    ):
        result = self.intermediate_features(
            x,
            state,
            key=key,
            inference=inference,
            checkpoint=checkpoint,
            n_last_blocks=1,
        )
        if state is None:
            return result[0]
        return result[0][0], result[1]

    __call__ = features
