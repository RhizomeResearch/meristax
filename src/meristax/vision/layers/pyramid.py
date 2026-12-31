"""Multi-scale feature pyramids for convolutional and transformer backbones."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core.layers.weight_init import init_conv_transpose
from meristax.vision.layers.attention import PartialAttention
from meristax.vision.layers.batch_norm import (
    BatchNormCall,
    ConvBatchNorm,
    SeparableConv,
)
from meristax.vision.layers.convolution import upsample_twofold
from meristax.vision.ops import upsample_nearest


class _Bottleneck(eqx.Module):
    cv1: ConvBatchNorm
    cv2: ConvBatchNorm

    def __init__(self, channels: int, *, key: PRNGKeyArray):
        a, b = jr.split(key)
        self.cv1 = ConvBatchNorm(channels, channels, 3, key=a)
        self.cv2 = ConvBatchNorm(channels, channels, 3, key=b)

    def __call__(self, x: jax.Array, call: BatchNormCall | None = None) -> jax.Array:
        return self.cv2(self.cv1(x, call), call)


class CSPStage(eqx.Module):
    """Split the projected features and fuse all successive bottleneck outputs."""

    in_proj: ConvBatchNorm
    blocks: tuple[_Bottleneck, ...]
    out_proj: ConvBatchNorm

    def __init__(
        self, in_channels: int, out_channels: int, depth: int, *, key: PRNGKeyArray
    ):
        a, b, *keys = jr.split(key, 2 + depth)
        if out_channels % 2:
            raise ValueError("CSPStage requires even out_channels.")
        hidden = out_channels // 2
        self.in_proj = ConvBatchNorm(in_channels, out_channels, key=a)
        self.blocks = tuple(_Bottleneck(hidden, key=k) for k in keys)
        self.out_proj = ConvBatchNorm((2 + depth) * hidden, out_channels, key=b)

    def __call__(self, x: jax.Array, call: BatchNormCall | None = None) -> jax.Array:
        parts = list(jnp.split(self.in_proj(x, call), 2))
        for block in self.blocks:
            parts.append(block(parts[-1], call))
        return self.out_proj(jnp.concatenate(parts), call)


class SPPF(eqx.Module):
    """Residual spatial pyramid using successive 5x5 max pools."""

    cv1: ConvBatchNorm
    cv2: ConvBatchNorm

    def __init__(self, channels: int, *, key: PRNGKeyArray):
        a, b = jr.split(key)
        if channels % 2:
            raise ValueError("SPPF requires even channels.")
        self.cv1 = ConvBatchNorm(channels, channels // 2, key=a)
        self.cv2 = ConvBatchNorm(2 * channels, channels, key=b)

    def __call__(self, x: jax.Array, call: BatchNormCall | None = None) -> jax.Array:
        parts = [self.cv1(x, call)]
        pool = eqx.nn.MaxPool2d(5, stride=1, padding=2)
        for _ in range(3):
            parts.append(pool(parts[-1]))
        return x + self.cv2(jnp.concatenate(parts), call)


class CSPPAFPN(eqx.Module):
    """Fuse three CHW maps ordered from high to low resolution at 2× intervals.

    The first two output widths must be even. The last must be divisible by
    eight for partial attention. ``pan_attention`` adds a second attention
    block after bottom-up fusion.
    """

    lat3: ConvBatchNorm
    lat4: ConvBatchNorm
    lat5: ConvBatchNorm
    sppf: SPPF
    p5_ctx: PartialAttention
    fpn_p4: CSPStage
    fpn_p3: CSPStage
    down_p3: SeparableConv
    pan_p4: CSPStage
    down_p4: SeparableConv
    pan_p5: CSPStage
    pan_p5_ctx: PartialAttention | None

    def __init__(
        self,
        in_channels: tuple[int, int, int],
        out_channels: tuple[int, int, int],
        depth: int,
        *,
        pan_attention: bool,
        key: PRNGKeyArray,
    ):
        a, b, c = out_channels
        keys = iter(jr.split(key, 12))
        self.lat3, self.lat4, self.lat5 = (
            ConvBatchNorm(i, o, key=next(keys))
            for i, o in zip(in_channels, out_channels, strict=True)
        )
        self.sppf = SPPF(c, key=next(keys))
        self.p5_ctx = PartialAttention(c, key=next(keys))
        self.fpn_p4 = CSPStage(b + c, b, depth, key=next(keys))
        self.fpn_p3 = CSPStage(a + b, a, depth, key=next(keys))
        self.down_p3 = SeparableConv(a, a, stride=2, key=next(keys))
        self.pan_p4 = CSPStage(a + b, b, depth, key=next(keys))
        self.down_p4 = SeparableConv(b, b, stride=2, key=next(keys))
        self.pan_p5 = CSPStage(b + c, c, depth, key=next(keys))
        self.pan_p5_ctx = PartialAttention(c, key=next(keys)) if pan_attention else None

    def __call__(
        self,
        features: tuple[jax.Array, jax.Array, jax.Array],
        call: BatchNormCall | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        x, y, z = features
        p3 = self.lat3(x, call)
        p4 = self.lat4(y, call)
        p5 = self.p5_ctx(self.sppf(self.lat5(z, call), call), call)
        n4 = self.fpn_p4(jnp.concatenate((upsample_nearest(p5), p4)), call)
        n3 = self.fpn_p3(jnp.concatenate((upsample_nearest(n4), p3)), call)
        o4 = self.pan_p4(jnp.concatenate((self.down_p3(n3, call), n4)), call)
        o5 = self.pan_p5(jnp.concatenate((self.down_p4(o4, call), p5)), call)
        if self.pan_p5_ctx is not None:
            o5 = self.pan_p5_ctx(o5, call)
        return n3, o4, o5


class PyramidLevel(eqx.Module):
    """One output level of a simple feature pyramid."""

    upsample: tuple[eqx.nn.ConvTranspose2d, ...]
    proj: eqx.nn.Conv2d
    conv: eqx.nn.Conv2d

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale: int,
        *,
        key: PRNGKeyArray,
    ):
        if scale not in (1, 2, 4):
            raise ValueError("PyramidLevel scale must be 1, 2 or 4.")
        num_upsample = {4: 2, 2: 1, 1: 0}[scale]
        key_proj, key_conv, *key_up = jr.split(key, 2 + num_upsample)
        widths = [in_channels // 2**i for i in range(num_upsample + 1)]
        self.upsample = tuple(
            init_conv_transpose(
                eqx.nn.ConvTranspose2d(width_in, width_out, 2, stride=2, key=subkey),
                key=subkey,
            )
            for width_in, width_out, subkey in zip(widths[:-1], widths[1:], key_up)
        )
        self.proj = eqx.nn.Conv2d(widths[-1], out_channels, 1, key=key_proj)
        self.conv = eqx.nn.Conv2d(
            out_channels, out_channels, 3, padding=1, key=key_conv
        )

    def __call__(self, x: Float[Array, "channels height width"]) -> jax.Array:
        for index, conv in enumerate(self.upsample):
            if index > 0:
                x = jax.nn.gelu(x, approximate=False)
            x = upsample_twofold(conv, x)
        return self.conv(self.proj(x))


class FeaturePyramid(eqx.Module):
    """Simple feature pyramid at scale factors 4, 2 and 1 of the trunk's map."""

    levels: tuple[PyramidLevel, PyramidLevel, PyramidLevel]

    def __init__(self, in_channels: int, out_channels: int, *, key: PRNGKeyArray):
        key4, key2, key1 = jr.split(key, 3)
        self.levels = (
            PyramidLevel(in_channels, out_channels, 4, key=key4),
            PyramidLevel(in_channels, out_channels, 2, key=key2),
            PyramidLevel(in_channels, out_channels, 1, key=key1),
        )

    def __call__(
        self, x: Float[Array, "channels height width"]
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        high, middle, low = self.levels
        return high(x), middle(x), low(x)
