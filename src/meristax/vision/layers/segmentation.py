"""Dense prediction heads for segmentation and keypoint supervision."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core.layers.norm import LayerNorm2d
from meristax.core.layers.weight_init import init_conv_transpose
from meristax.vision.layers.batch_norm import (
    BatchNormCall,
    ConvBatchNorm,
    SeparableConv,
    make_conv3x3,
)
from meristax.vision.layers.convolution import upsample_twofold
from meristax.vision.ops import resize_bilinear


def _resize(x: jax.Array, size: tuple[int, int]) -> jax.Array:
    if x.dtype == jnp.float64:
        return jax.image.resize(x, (x.shape[0], *size), "linear")
    return resize_bilinear(x, size).astype(x.dtype)


class AuxiliaryHead(eqx.Module):
    """Project a feature map to dense training logits."""

    stem: ConvBatchNorm | SeparableConv
    out: eqx.nn.Conv2d

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        *,
        separable: bool,
        key: PRNGKeyArray,
    ):
        a, b = jr.split(key)
        self.stem = make_conv3x3(
            in_channels, hidden_channels, separable=separable, key=a
        )
        self.out = eqx.nn.Conv2d(hidden_channels, out_channels, 1, key=b)

    def __call__(self, x: jax.Array, call: BatchNormCall | None = None) -> jax.Array:
        return self.out(self.stem(x, call))


class PrototypeHead(eqx.Module):
    """Fuse four pyramid levels into mask prototypes and auxiliary semantic logits."""

    p2_lat: ConvBatchNorm
    p3_lat: ConvBatchNorm
    p4_lat: ConvBatchNorm
    p5_lat: ConvBatchNorm
    s8_refine: ConvBatchNorm | SeparableConv
    s4_refine1: SeparableConv
    s4_refine2: SeparableConv
    out_proj: ConvBatchNorm
    sem_aux: AuxiliaryHead

    def __init__(
        self,
        in_channels: tuple[int, int, int, int],
        hidden_channels: int,
        num_masks: int,
        num_classes: int,
        *,
        separable: bool,
        key: PRNGKeyArray,
    ):
        keys = iter(jr.split(key, 9))
        self.p2_lat, self.p3_lat, self.p4_lat, self.p5_lat = (
            ConvBatchNorm(i, hidden_channels, key=next(keys)) for i in in_channels
        )
        self.s8_refine = make_conv3x3(
            hidden_channels, hidden_channels, separable=separable, key=next(keys)
        )
        self.s4_refine1 = SeparableConv(
            hidden_channels, hidden_channels, key=next(keys)
        )
        self.s4_refine2 = SeparableConv(
            hidden_channels, hidden_channels, key=next(keys)
        )
        self.out_proj = ConvBatchNorm(
            hidden_channels, num_masks, act="identity", key=next(keys)
        )
        self.sem_aux = AuxiliaryHead(
            hidden_channels,
            hidden_channels,
            num_classes,
            separable=True,
            key=next(keys),
        )

    def __call__(
        self,
        p2: jax.Array,
        features: tuple[jax.Array, jax.Array, jax.Array],
        call: BatchNormCall | None = None,
    ) -> tuple[jax.Array, jax.Array | None]:
        if call is None:
            call = BatchNormCall()
        p3, p4, p5 = features
        size = (p3.shape[1], p3.shape[2])
        x = (
            self.p3_lat(p3, call)
            + _resize(self.p4_lat(p4, call), size)
            + _resize(self.p5_lat(p5, call), size)
        )
        x = x + self.s8_refine(x, call)
        semantic = None if call.inference else self.sem_aux(x, call)
        x = _resize(x, (p2.shape[1], p2.shape[2])) + self.p2_lat(p2, call)
        x = x + self.s4_refine1(x, call)
        x = x + self.s4_refine2(x, call)
        return self.out_proj(x, call), semantic


class PixelStage(eqx.Module):
    """3x3 convolution, group norm and ReLU."""

    conv: eqx.nn.Conv2d
    norm: eqx.nn.GroupNorm

    def __init__(self, channels: int, *, key: PRNGKeyArray):
        self.conv = eqx.nn.Conv2d(channels, channels, 3, padding=1, key=key)
        self.norm = eqx.nn.GroupNorm(8, channels)

    def __call__(self, x: Float[Array, "channels height width"]) -> jax.Array:
        x = self.conv(x)
        return jax.nn.relu(self.norm(x.astype(jnp.float32)).astype(x.dtype))


class MaskUpsampler(eqx.Module):
    """Upsample decoder features fourfold, fusing the two high-resolution levels."""

    conv_s0: eqx.nn.Conv2d
    conv_s1: eqx.nn.Conv2d
    deconvs: tuple[eqx.nn.ConvTranspose2d, eqx.nn.ConvTranspose2d]
    norm: LayerNorm2d

    def __init__(self, dim: int, *, key: PRNGKeyArray):
        key_s0, key_s1, key_d0, key_d1 = jr.split(key, 4)
        self.conv_s0 = eqx.nn.Conv2d(dim, dim // 8, 1, key=key_s0)
        self.conv_s1 = eqx.nn.Conv2d(dim, dim // 4, 1, key=key_s1)
        self.deconvs = (
            init_conv_transpose(
                eqx.nn.ConvTranspose2d(dim, dim // 4, 2, stride=2, key=key_d0),
                key=key_d0,
            ),
            init_conv_transpose(
                eqx.nn.ConvTranspose2d(dim // 4, dim // 8, 2, stride=2, key=key_d1),
                key=key_d1,
            ),
        )
        self.norm = LayerNorm2d(dim // 4)

    def project(
        self, high_res: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        """Project the two high-resolution levels to the upsampler's widths."""
        high, middle = high_res
        return self.conv_s0(high), self.conv_s1(middle)

    def __call__(
        self,
        image: Float[Array, "dim grid grid"],
        high_res: tuple[jax.Array, jax.Array],
    ) -> Float[Array, "pixel height width"]:
        """Upsample ``image``, adding levels already passed through :meth:`project`."""
        high, middle = high_res
        x = upsample_twofold(self.deconvs[0], image) + middle
        x = jax.nn.gelu(self.norm(x), approximate=False)
        x = upsample_twofold(self.deconvs[1], x) + high
        return jax.nn.gelu(x, approximate=False)
