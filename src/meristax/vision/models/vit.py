__all__ = [
    "VisionTransformer",
    "dinov2_vitb14",
    "dinov2_vitb14_reg",
    "dinov2_vitg14",
    "dinov2_vitg14_reg",
    "dinov2_vitl14",
    "dinov2_vitl14_reg",
    # DINOv2
    "dinov2_vits14",
    "dinov2_vits14_reg",
    "dinov3_vit7b16_pretrain_lvd1689m",
    "dinov3_vit7b16_pretrain_sat493m",
    "dinov3_vitb16_pretrain_lvd1689m",
    "dinov3_vith16plus_pretrain_lvd1689m",
    "dinov3_vitl16_pretrain_lvd1689m",
    "dinov3_vitl16_pretrain_sat493m",
    # DINOv3
    "dinov3_vits16_pretrain_lvd1689m",
    "dinov3_vits16plus_pretrain_lvd1689m",
    "eupe_vitb16",
    "eupe_vits16",
    # EUPE
    "eupe_vitt16",
    "lingbot_vitb16",
    "lingbot_vitg16",
    "lingbot_vitl16",
    # LingBot-Vision
    "lingbot_vits16",
    # SigLIP2
    "siglip2_vitb16_224",
    "siglip2_vitb16_256",
    "siglip2_vitb16_384",
    "siglip2_vitb16_512",
    "siglip2_vitb32_256",
    "siglip2_vitgiantopt16_256",
    "siglip2_vitgiantopt16_384",
    "siglip2_vitl16_256",
    "siglip2_vitl16_384",
    "siglip2_vitl16_512",
    "siglip2_vitso400m14_224",
    "siglip2_vitso400m14_378",
    "siglip2_vitso400m16_256",
    "siglip2_vitso400m16_384",
    "siglip2_vitso400m16_512",
    "tips_vitb14_hr",
    "tips_vitg14_hr",
    "tips_vitg14_lr",
    "tips_vitl14_hr",
    # TIPS
    "tips_vits14_hr",
    "tips_vitso400m14_hr",
    "vit5_base",
    "vit5_large",
    # ViT-5
    "vit5_small",
    "vit5_xlarge",
    "vit_base_patch16_224",
    "vit_base_patch32_224",
    "vit_huge_patch14_224",
    "vit_huge_patch16_224",
    "vit_large_patch16_224",
    "vit_large_patch32_224",
    "vit_small_patch16_224",
    "vit_small_patch32_224",
    # Standard ViT presets
    "vit_tiny_patch16_224",
    "vit_tiny_patch32_224",
]

from collections.abc import Callable, Sequence
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from einops import rearrange
from jaxtyping import Array, Float, Int, PRNGKeyArray

from meristax.core._prng import site_key, split_for_mode
from meristax.core.factory import build_model_variant
from meristax.core.intermediates import intermediate_indices
from meristax.core.layers._apply import _apply_linear
from meristax.core.layers.activation import get_act
from meristax.core.layers.ffn import get_ffn
from meristax.core.layers.generic import (
    BlockChunk,
    count_chunk_blocks,
    make_transformer_block_chunk,
)
from meristax.core.layers.norm import get_norm
from meristax.core.layers.rotary import RotaryFactors
from meristax.core.layers.weight_init import WeightInit, init_linear
from meristax.registry import register_model
from meristax.utils import make_drop_path_schedule, pool_sd, to_list
from meristax.vision.layers.attention import (
    get_attn,
    get_attn_block,
)
from meristax.vision.layers.patch import PatchEmbedding
from meristax.vision.layers.posemb import CompositeVisionRoPE, LearnedPosEmbed
from meristax.vision.models._embedding import build_local_rope, build_token_embeddings
from meristax.vision.naflex import NaFlexImage


def _validate_naflex_image(
    x: NaFlexImage,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Validate static shapes/dtypes of a ``NaFlexImage`` and derive its valid mask."""
    patches = jnp.asarray(x.patches)
    coords = jnp.asarray(x.coords)
    grid_shape = jnp.asarray(x.grid_shape)
    if patches.ndim != 4:
        raise ValueError(
            "NaFlexImage.patches must have shape (N, C, patch_h, patch_w), "
            f"got {patches.shape}."
        )
    if coords.ndim != 2 or coords.shape != (patches.shape[0], 2):
        raise ValueError(
            f"NaFlexImage.coords must have shape ({patches.shape[0]}, 2), "
            f"got {coords.shape}."
        )
    if not jnp.issubdtype(coords.dtype, jnp.integer):
        raise ValueError(
            f"NaFlexImage.coords must have an integer dtype, got {coords.dtype}."
        )
    if grid_shape.shape != (2,):
        raise ValueError(
            f"NaFlexImage.grid_shape must have shape (2,), got {grid_shape.shape}."
        )
    if not jnp.issubdtype(grid_shape.dtype, jnp.integer):
        raise ValueError(
            "NaFlexImage.grid_shape must have an integer dtype, "
            f"got {grid_shape.dtype}."
        )
    patch_valid = (
        (coords[:, 0] >= 0)
        & (coords[:, 1] >= 0)
        & (coords[:, 0] < grid_shape[0])
        & (coords[:, 1] < grid_shape[1])
    )
    return patches, coords, grid_shape, patch_valid


def _merge_naflex_attn_mask(kwargs: dict, token_valid: jax.Array) -> dict:
    """Combine a NaFlex valid-key mask with any caller-supplied ``attn_mask``."""
    user_attn_mask = kwargs.get("attn_mask")
    if user_attn_mask is None:
        attn_mask = token_valid[None, :]
    else:
        attn_mask = (jnp.asarray(user_attn_mask) != 0) & token_valid
    return {**kwargs, "attn_mask": attn_mask}


def _extend_naflex_token_valid(
    current_valid: jax.Array,
    delta: int,
    insert_index: int = 0,
) -> jax.Array:
    """Insert ``delta`` valid token entries at *insert_index* after ``token_transform``."""
    if delta < 0:
        raise ValueError("token_transform cannot shrink a NaFlexImage sequence.")
    if delta == 0:
        return current_valid
    if not 0 <= insert_index <= current_valid.shape[0]:
        raise ValueError(
            f"token_transform insert_index={insert_index} is out of range for "
            f"sequence length {current_valid.shape[0]}."
        )
    inserted = jnp.ones((delta,), dtype=jnp.bool_)
    if insert_index == 0:
        return jnp.concatenate([inserted, current_valid], axis=0)
    return jnp.concatenate(
        [current_valid[:insert_index], inserted, current_valid[insert_index:]],
        axis=0,
    )


@register_model("vit", modality="vision")
class VisionTransformer(eqx.Module):
    """Vision Transformer (ViT) implementation.

    A transformer architecture for image processing that divides input images into patches,
    processes them through transformer blocks, and includes options for class tokens,
    registration tokens, and various pooling strategies.

    Attributes:
        patch_embed: Patch embedding layer
        global_pos_embed: Model-level positional embedding applied after patching (e.g. APE)
        local_pos_embed: Block-level positional embedding passed to each attention block (e.g. RoPE)
        cls_token: Class token for classification (optional)
        reg_tokens: Registration tokens for alignment (optional)
        blocks: List of transformer blocks
        pos_drop: Positional dropout layer
        norm: Normalization layer
        head: Classification head
        dim: Model dimension
        num_patches: Number of image patches
        global_pool: Global pooling strategy
        num_reg_tokens: Number of registration tokens
        num_prefix_tokens: Number of class and register tokens before the patches
        num_suffix_tokens: Number of register tokens after the patches
        num_embedded_prefix_tokens: Number of embedded prefix tokens
        global_pos_embed_cls: Whether the class token receives global positional embedding
        global_pos_embed_reg: Whether reg tokens receive global positional embedding
        local_pos_embed_reg: Whether reg tokens receive local positional embedding (RoPE)
        embed_len: Total embedding length
        dynamic_img_size: Whether to support dynamic image sizes
        antialias: Whether to use antialiasing in interpolation

    Random initialization draws ``global_pos_embed``, ``cls_token`` and
    ``reg_tokens`` from zero-mean normals with standard deviations
    ``pos_embed_init_std`` (``None`` for ``dim ** -0.5``),
    ``cls_token_init_std`` and ``reg_tokens_init_std``, and starts
    ``mask_token`` at zero. ``pos_embed_prefix_init_std``, when set, replaces
    the standard deviation of the table's rows for prefix tokens. The defaults
    are timm's ``VisionTransformer.init_weights`` (v1.0.26
    ``vision_transformer.py`` lines 931-936); the presets set each family's
    reference values.

    ``weight_init`` redraws the linear layers of the blocks and the head, and
    the patch convolution, under a scheme of
    :mod:`meristax.core.layers.weight_init`. The default ``"timm"`` is the init
    of timm (lines 931-939 and 1305-1316), DINOv2 (``vision_transformer.py`` at
    e1277af, lines 172-177 and 332-337), DINOv3 (6876159, lines 40-56 and
    182-188), EUPE (7319b8b, the same lines), LingBot-Vision (151e463,
    ``vit.py`` lines 52-68 and 184-190) and ViT-5 (b7b0796,
    ``models_vit5.py`` lines 185-196). Their patch convolutions keep the
    PyTorch default draw that Equinox shares, which DINOv3, EUPE and
    LingBot-Vision restate in ``PatchEmbed.reset_parameters``. The SigLIP2 and
    TIPS presets use ``"jax"``.
    """

    patch_embed: PatchEmbedding
    global_pos_embed: LearnedPosEmbed | None
    local_pos_embed: CompositeVisionRoPE | None
    cls_token: jax.Array | None
    reg_tokens: jax.Array | None
    mask_token: jax.Array | None
    blocks: tuple[BlockChunk, ...]
    pos_drop: eqx.nn.Dropout
    norm: eqx.Module
    local_cls_norm: eqx.Module | None
    head: eqx.Module

    dim: int = eqx.field(static=True)
    embed_size: int = eqx.field(static=True)
    num_patches: int = eqx.field(static=True)
    global_pool: str = eqx.field(static=True)
    num_reg_tokens: int = eqx.field(static=True)
    num_prefix_tokens: int = eqx.field(static=True)
    num_suffix_tokens: int = eqx.field(static=True)
    num_embedded_prefix_tokens: int = eqx.field(static=True)
    global_pos_embed_cls: bool = eqx.field(static=True)
    global_pos_embed_reg: bool = eqx.field(static=True)
    local_pos_embed_reg: bool = eqx.field(static=True)
    embed_len: int = eqx.field(static=True)
    dynamic_img_size: bool = eqx.field(static=True)
    antialias: bool = eqx.field(static=True)

    def __init__(
        self,
        img_size: int,
        in_channels: int,
        dim: int,
        patch_size: int,
        num_heads: int | list[int],
        depths: list[int],
        *,
        key: PRNGKeyArray,
        use_mask_token: bool = False,
        dynamic_img_size: bool = False,
        dynamic_img_pad: bool = False,
        class_token: bool = True,
        global_pos_embed_cls: bool = True,
        global_pos_embed_reg: bool = False,
        local_pos_embed_reg: bool = False,
        reg_tokens: int = 4,
        reg_tokens_after_patches: bool = False,
        use_global_pos_embed: bool = True,
        use_local_pos_embed: bool = False,
        local_pos_embed_config_patch: dict | None = None,
        local_pos_embed_config_reg: dict | None = None,
        pos_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        drop_path_uniform: bool = False,
        block: str | type[eqx.Module] = "attentionblock",
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        act_layer: str | Callable = "gelu",
        attn_layer: str | type[eqx.Module] = "attention",
        ffn_layer: str | type[eqx.Module] = "mlp",
        ffn_bias: bool = True,
        ffn_kwargs: dict | None = None,
        norm_layer: str | type[eqx.Module] = "layernorm",
        untie_global_and_local_cls_norm: bool = False,
        init_values: float | None = None,
        global_pool: Literal[
            "", "token", "cls_patch_mean", "avg", "avgmax", "max"
        ] = "avg",
        num_classes: int | None = 1000,
        interpolate_antialias: bool = False,
        interpolate_mode: Literal["bicubic", "bilinear"] = "bicubic",
        interpolate_offset: float = 0.0,
        pos_embed_init_std: float | None = 0.02,
        pos_embed_prefix_init_std: float | None = None,
        cls_token_init_std: float = 1e-6,
        reg_tokens_init_std: float = 1e-6,
        eps: float = 1e-5,
        weight_init: WeightInit = "timm",
    ):
        local_pos_embed_config_patch = (
            {
                "strategy": "period",
                "base": 100.0,
                "normalize_coords": "separate",
                "dtype": jnp.float32,
            }
            if local_pos_embed_config_patch is None
            else local_pos_embed_config_patch
        )
        local_pos_embed_config_reg = (
            {
                "strategy": "period",
                "base": 100.0,
                "normalize_coords": "separate",
                "dtype": jnp.float32,
            }
            if local_pos_embed_config_reg is None
            else local_pos_embed_config_reg
        )
        ffn_kwargs = {} if ffn_kwargs is None else ffn_kwargs
        # timm's VisionTransformer asserts ``class_token or global_pool != 'token'``;
        # without a class token both readouts would return a register or patch.
        if not class_token and global_pool in ("token", "cls_patch_mean"):
            raise ValueError(
                f"global_pool={global_pool!r} reads the class token; build the "
                "model with class_token=True or pool the patches instead."
            )
        depth = sum(depths)
        key_patchemb, key_posemb, key_cls, key_reg, key_head, *block_subkeys = jr.split(
            key, 5 + len(depths)
        )
        self.dim = dim
        self.num_prefix_tokens = 1 if class_token else 0
        self.num_suffix_tokens = reg_tokens if reg_tokens_after_patches else 0
        self.num_prefix_tokens += reg_tokens - self.num_suffix_tokens
        self.num_reg_tokens = reg_tokens
        self.dynamic_img_size = dynamic_img_size
        self.antialias = interpolate_antialias
        self.global_pos_embed_cls = global_pos_embed_cls
        self.global_pos_embed_reg = global_pos_embed_reg
        self.local_pos_embed_reg = local_pos_embed_reg
        self.global_pool = global_pool
        self.embed_size = img_size // patch_size

        block = get_attn_block(block)
        attn_layer = get_attn(attn_layer)
        ffn_layer = get_ffn(ffn_layer)
        norm_layer = get_norm(norm_layer)
        act_layer = get_act(act_layer)

        embeddings = build_token_embeddings(
            img_size=img_size,
            in_channels=in_channels,
            dim=dim,
            patch_size=patch_size,
            class_token=class_token,
            reg_tokens=reg_tokens,
            use_mask_token=use_mask_token,
            dynamic_img_size=dynamic_img_size,
            dynamic_img_pad=dynamic_img_pad,
            global_pos_embed_cls=global_pos_embed_cls,
            global_pos_embed_reg=global_pos_embed_reg,
            use_global_pos_embed=use_global_pos_embed,
            interpolate_antialias=interpolate_antialias,
            interpolate_mode=interpolate_mode,
            interpolate_offset=interpolate_offset,
            embed_size=self.embed_size,
            pos_embed_init_std=pos_embed_init_std,
            pos_embed_prefix_init_std=pos_embed_prefix_init_std,
            cls_token_init_std=cls_token_init_std,
            reg_tokens_init_std=reg_tokens_init_std,
            weight_init=weight_init,
            key_patchemb=key_patchemb,
            key_posemb=key_posemb,
            key_cls=key_cls,
            key_reg=key_reg,
        )
        self.patch_embed = embeddings.patch_embed
        self.num_patches = embeddings.num_patches
        self.cls_token = embeddings.cls_token
        self.reg_tokens = embeddings.reg_tokens
        self.mask_token = embeddings.mask_token
        self.num_embedded_prefix_tokens = embeddings.num_embedded_prefix_tokens
        self.embed_len = embeddings.embed_len
        self.global_pos_embed = embeddings.global_pos_embed

        self.local_pos_embed = build_local_rope(
            dim=dim,
            num_heads=num_heads,
            use_local_pos_embed=use_local_pos_embed,
            class_token=class_token,
            local_pos_embed_reg=local_pos_embed_reg,
            # Rotary rows are built in class, register, patch order and then
            # reordered with the tokens (see ``_to_token_order``).
            num_prefix_tokens=self.num_prefix_tokens + self.num_suffix_tokens,
            num_reg_tokens=self.num_reg_tokens,
            config_patch=local_pos_embed_config_patch,
            config_reg=local_pos_embed_config_reg,
            static_heads_error=(
                "Local pos embedding (RoPE) currently requires a static number of heads."
            ),
        )
        self.pos_drop = eqx.nn.Dropout(pos_drop_rate)

        dpr = make_drop_path_schedule(
            drop_path_rate, [depth], uniform=drop_path_uniform
        )

        n_chunks = len(depths)
        dims = to_list(dim, n_chunks)
        num_heads = to_list(num_heads, n_chunks)
        attn_layer = to_list(attn_layer, n_chunks)
        self.blocks = tuple(
            chunk
            for i, depth in enumerate(depths)
            if (
                chunk := make_transformer_block_chunk(
                    depth=depths[i],
                    dim=dims[i],
                    num_heads=num_heads[i],
                    block=block,
                    attn_layer=attn_layer[i],
                    ffn_layer=ffn_layer,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    qk_norm=qk_norm,
                    attn_drop=attn_drop,
                    proj_drop=proj_drop,
                    act_layer=act_layer,
                    ffn_bias=ffn_bias,
                    ffn_kwargs=ffn_kwargs,
                    norm_layer=norm_layer,
                    eps=eps,
                    drop_path=dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                    init_values=init_values,
                    weight_init=weight_init,
                    key=block_subkeys[i],
                )
            )
            is not None
        )

        self.norm = norm_layer(dim, eps=eps)

        # WARNING: This has no effect in the code.
        # This norm layer is created to hold some training-only norm layer of Dinov3
        self.local_cls_norm = (
            norm_layer(dim, eps=eps) if untie_global_and_local_cls_norm else None
        )

        head_in_features = 2 * dim if global_pool == "cls_patch_mean" else dim
        self.head = (
            init_linear(
                eqx.nn.Linear(head_in_features, num_classes, key=key_head),
                weight_init,
                "head",
                key=key_head,
            )
            if num_classes is not None and num_classes > 0
            else eqx.nn.Identity()
        )

    def features(
        self,
        x: Float[Array, "channels height width"] | NaFlexImage,
        key: PRNGKeyArray | None = None,
        mask: Int[Array, "..."] | None = None,
        inference: bool | None = None,
        *,
        token_transform: Callable | None = None,
        token_transform_key: PRNGKeyArray | None = None,
        **kwargs,
    ) -> Float[Array, "seqlen dim"]:
        """Extract features from a dense CHW image or a :class:`NaFlexImage`.

        Args:
            x: Input image tensor ``(C, H, W)`` or a :class:`NaFlexImage`
            inference: Whether to run stochastic layers in inference mode;
                True disables dropout and drop-path.
            key: PRNG key for random operations
            mask: optional binary mask of the size of the input after patch
                embedding (``(embed_h, embed_w)`` for CHW inputs or ``(N,)`` for
                :class:`NaFlexImage`)
            token_transform: Optional hook
                ``token_transform(tokens, rotary, layer_index, H, W, key,
                inference) -> (tokens, rotary)`` called before every
                transformer layer, block chunks unrolled, or once with
                ``layer_index=0`` when the model has no blocks. ``tokens`` are
                in the model's order and ``rotary`` holds the RoPE factors of
                those rows (``None`` without RoPE); a hook that changes the
                token count must return rotary factors for the new rows.
                Prompt tuning (``meristax.training.PromptedModel``) inserts its
                prompts through this hook, so it embeds and runs the blocks
                exactly as this method does without one.
            token_transform_key: Key split into one key per layer for
                ``token_transform``; the hook gets ``None`` keys without it.

        Returns:
            Processed feature tensor
        """
        key_pos = split_for_mode(key, len(self.blocks) + 1, inference=inference)[0]
        if isinstance(x, NaFlexImage):
            tokens, token_valid, coords, grid_shape, rotary = (
                self._prepare_naflex_tokens(
                    x,
                    key=key_pos,
                    mask=mask,
                    inference=inference,
                )
            )
            return self._run_blocks(
                (tokens, grid_shape[0], grid_shape[1], rotary),
                key=key,
                inference=inference,
                token_transform=token_transform,
                token_transform_key=token_transform_key,
                naflex=(coords, grid_shape, token_valid),
                **kwargs,
            )

        x, H, W, rotary = self._prepare_tokens(
            x,
            key=key_pos,
            mask=mask,
            inference=inference,
        )
        return self._run_blocks(
            (x, H, W, rotary),
            key=key,
            inference=inference,
            token_transform=token_transform,
            token_transform_key=token_transform_key,
            **kwargs,
        )

    def intermediate_features(
        self,
        x: Float[Array, "channels height width"] | NaFlexImage,
        key: PRNGKeyArray | None = None,
        mask: Int[Array, "..."] | None = None,
        inference: bool | None = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
        apply_norm: bool = False,
        **kwargs,
    ) -> tuple[Float[Array, "seqlen dim"], ...]:
        """Return selected token outputs, optionally after the final norm."""

        total = count_chunk_blocks(self.blocks)
        wanted = intermediate_indices(
            total, indices=indices, n_last_blocks=n_last_blocks
        )
        key_pos, *block_subkeys = split_for_mode(
            key, len(self.blocks) + 1, inference=inference
        )
        is_naflex = isinstance(x, NaFlexImage)
        if is_naflex:
            tokens, token_valid, coords, grid_shape, rotary = (
                self._prepare_naflex_tokens(
                    x,
                    key=key_pos,
                    mask=mask,
                    inference=inference,
                )
            )
            block_kwargs = _merge_naflex_attn_mask(kwargs, token_valid)
            H = W = None
        else:
            tokens, H, W, rotary = self._prepare_tokens(
                x,
                key=key_pos,
                mask=mask,
                inference=inference,
            )
            token_valid = coords = grid_shape = None
            block_kwargs = kwargs

        outputs = []
        offset = 0
        for blk, key_block in zip(self.blocks, block_subkeys):
            if self.local_pos_embed is not None and not inference:
                key_pos, key_rope = jr.split(key_pos, 2)
                if is_naflex:
                    assert coords is not None and grid_shape is not None
                    rotary = self._naflex_rotary_factors(
                        coords, grid_shape, inference=False, key=key_rope
                    )
                else:
                    assert H is not None and W is not None
                    rotary = self._rotary_factors(H, W, inference=False, key=key_rope)
            blocks = blk.blocks
            n_blocks = 0 if blocks is None else len(blocks)
            local_indices = tuple(
                i - offset for i in sorted(wanted) if offset <= i < offset + n_blocks
            )
            if local_indices:
                tokens, chunk_outputs = blk.intermediate_features(
                    tokens,
                    rotary=rotary,
                    inference=inference,
                    key=key_block,
                    indices=local_indices,
                    **block_kwargs,
                )
                for output in chunk_outputs:
                    out = jax.vmap(self.norm)(output) if apply_norm else output
                    if token_valid is not None:
                        out = jnp.where(token_valid[:, None], out, jnp.zeros_like(out))
                    outputs.append(out)
            else:
                tokens = blk(
                    tokens,
                    rotary=rotary,
                    inference=inference,
                    key=key_block,
                    **block_kwargs,
                )
            offset += n_blocks

        return tuple(outputs)

    def feature_metadata(
        self,
        x: Float[Array, "channels height width"] | NaFlexImage,
        *args,
        endpoint: str,
        endpoint_options: dict,
    ) -> dict:
        """Describe token geometry for explicit feature extraction contracts."""

        del args
        patch_height, patch_width = self.patch_embed.patch_size
        patch_size = (int(patch_height), int(patch_width))
        if isinstance(x, NaFlexImage):
            _validate_naflex_image(x)
            input_size: tuple[int, int] | None = None
            grid_size: tuple[int, int] | None = None
            patch_padding: tuple[int, int] | None = None
        else:
            if x.ndim != 3:
                raise ValueError(
                    "VisionTransformer feature metadata requires one CHW image."
                )
            input_size = (int(x.shape[-2]), int(x.shape[-1]))
            grid_size = self.patch_embed.dynamic_feat_size(input_size)
            patch_padding = (
                grid_size[0] * patch_size[0] - input_size[0],
                grid_size[1] * patch_size[1] - input_size[1],
            )
        registers = tuple(f"register_{index}" for index in range(self.num_reg_tokens))
        num_prefix_registers = self.num_reg_tokens - self.num_suffix_tokens
        prefix_tokens = (("cls",) if self.cls_token is not None else ()) + registers[
            :num_prefix_registers
        ]
        suffix_tokens = registers[num_prefix_registers:]

        layer_indices: tuple[int, ...] = ()
        if endpoint == "intermediate_features":
            total = count_chunk_blocks(self.blocks)
            layer_indices = tuple(
                sorted(
                    intermediate_indices(
                        total,
                        indices=endpoint_options.get("indices"),
                        n_last_blocks=endpoint_options.get("n_last_blocks"),
                    )
                )
            )

        endpoint_normalization = "none"
        if endpoint == "forward_features" or endpoint_options.get("apply_norm", False):
            endpoint_normalization = "encoder_final_norm"

        return {
            "input_size": input_size,
            "patch_size": patch_size,
            "patch_padding": patch_padding,
            "grid_size": grid_size,
            "prefix_tokens": prefix_tokens,
            "suffix_tokens": suffix_tokens,
            "tokens_include_prefix": endpoint != "forward_features",
            "layer_indices": layer_indices,
            "endpoint_normalization": endpoint_normalization,
            "positional_configuration": self._feature_position_configuration(),
        }

    def _feature_position_configuration(self) -> tuple[tuple[str, str], ...]:
        configuration = [
            (
                "global.type",
                "none"
                if self.global_pos_embed is None
                else type(self.global_pos_embed).__name__,
            ),
            (
                "local.type",
                "none"
                if self.local_pos_embed is None
                else type(self.local_pos_embed).__name__,
            ),
        ]
        if self.global_pos_embed is not None:
            global_pos_embed = self.global_pos_embed
            configuration.extend(
                (
                    ("global.embed_size", str(global_pos_embed.embed_size)),
                    ("global.antialias", str(global_pos_embed.antialias)),
                )
            )
            # Omitted when they equal the setting implied before these options
            # existed (bicubic, no offset), so such records keep their keys.
            if global_pos_embed.interpolation != "bicubic":
                configuration.append(
                    ("global.interpolation", global_pos_embed.interpolation)
                )
            if global_pos_embed.interpolate_offset:
                configuration.append(
                    (
                        "global.interpolate_offset",
                        str(global_pos_embed.interpolate_offset),
                    )
                )
        if self.local_pos_embed is not None:
            patch_rope = self.local_pos_embed.patch_rope
            configuration.extend(
                (
                    ("local.strategy", str(patch_rope.strategy)),
                    ("local.normalize_coords", str(patch_rope.normalize_coords)),
                    ("local.shift_coords", str(patch_rope.shift_coords)),
                    ("local.jitter_coords", str(patch_rope.jitter_coords)),
                    ("local.rescale_coords", str(patch_rope.rescale_coords)),
                    ("local.dtype", str(patch_rope.dtype)),
                )
            )
        return tuple(configuration)

    def _prepare_tokens(
        self,
        x: Float[Array, "channels height width"],
        *,
        key: PRNGKeyArray | None,
        mask: Int[Array, "embed_h embed_w"] | None,
        inference: bool | None,
    ):
        x = self.patch_embed(x)

        if mask is not None:
            assert self.mask_token is not None, (
                "To use masked forward, init the model with `use_mask_token=True`."
            )
            if self.dynamic_img_size:
                mask = rearrange(mask, "h w -> 1 h w")
                value = rearrange(self.mask_token, "1 c -> c 1 1")
            else:
                mask = rearrange(mask, "h w -> (h w) 1")
                value = self.mask_token
            x = jnp.where(mask, x, value.astype(x.dtype))

        H = W = self.embed_size
        if self.dynamic_img_size:
            _, H, W = x.shape

        if self.global_pos_embed is not None:
            x = self.global_pos_embed(
                x,
                cls_token=self.cls_token,
                reg_tokens=self.reg_tokens,
                dynamic_img_size=self.dynamic_img_size,
            )
        else:
            prefix = [t for t in (self.cls_token, self.reg_tokens) if t is not None]
            if self.dynamic_img_size:
                x = rearrange(x, "c h w -> (h w) c")
            x = jnp.concatenate([*prefix, x], axis=0) if prefix else x
        x = self._to_token_order(x)
        # timm drops the embedded tokens, prefix tokens included, right after
        # the position embedding (pytorch-image-models v1.0.26,
        # vision_transformer.py:1075). Without a global embedding this follows
        # timm's Eva, which builds its RoPE-only models such as DINOv3 and
        # drops unconditionally (eva.py:894, :2720), rather than
        # VisionTransformer, which skips the dropout (:1046-1047). A site key
        # leaves ``key`` to the rotary jitter that ``_run_blocks`` splits.
        x = self.pos_drop(
            x, inference=inference, key=site_key(key, 0, inference=inference)
        )

        rotary = None
        if self.local_pos_embed is not None and inference:
            rotary = self._rotary_factors(H, W, inference=True, key=key)
        return x, H, W, rotary

    def _prepare_naflex_tokens(
        self,
        x: NaFlexImage,
        *,
        key: PRNGKeyArray | None,
        mask: Int[Array, "..."] | None,
        inference: bool | None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, RotaryFactors | None]:
        patches, coords, grid_shape, patch_valid = _validate_naflex_image(x)
        tokens = self.patch_embed.embed_patches(patches)

        if mask is not None:
            assert self.mask_token is not None, (
                "To use masked forward, init the model with `use_mask_token=True`."
            )
            mask_arr = jnp.asarray(mask)
            if mask_arr.shape != (patches.shape[0],):
                raise ValueError(
                    f"For NaFlexImage inputs, mask must have shape ({patches.shape[0]},), "
                    f"got {mask_arr.shape}."
                )
            tokens = jnp.where(
                mask_arr[:, None], tokens, self.mask_token.astype(tokens.dtype)
            )

        tokens = jnp.where(patch_valid[:, None], tokens, jnp.zeros_like(tokens))

        if self.global_pos_embed is not None:
            tokens = self.global_pos_embed.apply_for_positions(
                tokens,
                coords,
                grid_shape,
                valid_mask=patch_valid,
                cls_token=self.cls_token,
                reg_tokens=self.reg_tokens,
            )
        else:
            prefix = [t for t in (self.cls_token, self.reg_tokens) if t is not None]
            tokens = jnp.concatenate([*prefix, tokens], axis=0) if prefix else tokens

        tokens = self._to_token_order(tokens)
        token_valid = self._naflex_token_valid(patch_valid)

        tokens = self.pos_drop(
            tokens, inference=inference, key=site_key(key, 0, inference=inference)
        )
        tokens = jnp.where(token_valid[:, None], tokens, jnp.zeros_like(tokens))

        rotary = None
        if self.local_pos_embed is not None and inference:
            rotary = self._naflex_rotary_factors(
                coords, grid_shape, inference=True, key=key
            )
        return tokens, token_valid, coords, grid_shape, rotary

    def _naflex_token_valid(self, patch_valid: Array) -> jax.Array:
        """Build the ``(seqlen,)`` boolean mask matching the model's token order."""
        parts = []
        if self.num_prefix_tokens:
            parts.append(jnp.ones((self.num_prefix_tokens,), dtype=jnp.bool_))
        parts.append(patch_valid)
        if self.num_suffix_tokens:
            parts.append(jnp.ones((self.num_suffix_tokens,), dtype=jnp.bool_))
        return jnp.concatenate(parts, axis=0) if len(parts) > 1 else patch_valid

    def _to_token_order(self, x: jax.Array) -> jax.Array:
        """Move rows from class, register, patch order to the model's order.

        ViT-5 appends its registers after the patches (``models_vit5.py``,
        wangf3014/ViT-5 at b7b0796, lines 225-227); other families keep them
        before the patches.
        """
        if not self.num_suffix_tokens:
            return x
        start = self.num_prefix_tokens
        end = start + self.num_suffix_tokens
        return jnp.concatenate([x[:start], x[end:], x[start:end]], axis=0)

    def _rotary_factors(
        self,
        H: int,
        W: int,
        *,
        inference: bool,
        key: PRNGKeyArray | None,
    ) -> RotaryFactors:
        assert self.local_pos_embed is not None
        factors = self.local_pos_embed.get_factors(
            H=H, W=W, inference=inference, key=key
        )
        if not self.num_suffix_tokens:
            return factors
        return jax.tree.map(self._to_token_order, factors)

    def _naflex_rotary_factors(
        self,
        coords: jax.Array,
        grid_shape: jax.Array,
        *,
        inference: bool,
        key: PRNGKeyArray | None,
    ) -> RotaryFactors:
        assert self.local_pos_embed is not None
        factors = self.local_pos_embed.get_factors_for_positions(
            coords, grid_shape, inference=inference, key=key
        )
        if not self.num_suffix_tokens:
            return factors
        return jax.tree.map(self._to_token_order, factors)

    def prepare_tokens(
        self,
        x: Float[Array, "channels height width"],
        *,
        key: PRNGKeyArray | None,
        inference: bool,
    ) -> tuple[jax.Array, int, int, RotaryFactors | None]:
        """Prepare image tokens and spatial rotary factors for block execution.

        The token order is class, registers, patches, or class, patches,
        registers when ``num_suffix_tokens`` is set. The returned rotary
        factors follow that same order and may be extended with query rows.
        """
        if isinstance(x, NaFlexImage):
            raise ValueError(
                "prepare_tokens requires a dense CHW image; pass a NaFlexImage to "
                "features(), forward_features(), intermediate_features(), or __call__()."
            )
        tokens, height, width, rotary = self._prepare_tokens(
            x, key=key, mask=None, inference=inference
        )
        if rotary is None and self.local_pos_embed is not None:
            rotary = self._rotary_factors(height, width, inference=inference, key=key)
        return tokens, height, width, rotary

    @property
    def num_blocks(self) -> int:
        """Number of transformer blocks in execution order."""
        return self._num_block_layers()

    def block_at(self, index: int) -> eqx.Module:
        """Return one logical transformer block, including chunked models."""
        if not 0 <= index < self.num_blocks:
            raise IndexError(f"Transformer block index {index} is out of range.")
        for chunk in self.blocks:
            blocks = chunk.blocks or ()
            size = len(blocks)
            if index < size:
                return blocks[index]
            index -= size
        raise AssertionError("Block inventory disagrees with num_blocks.")

    def _run_blocks(
        self,
        prepared,
        *,
        key: PRNGKeyArray | None,
        inference: bool | None,
        token_transform: Callable | None = None,
        token_transform_key: PRNGKeyArray | None = None,
        naflex: tuple[jax.Array, jax.Array, jax.Array] | None = None,
        **kwargs,
    ) -> Float[Array, "seqlen dim"]:
        """Run prepared tokens, optionally transforming them before each layer."""

        x, H, W, rotary = prepared
        key_pos, *block_subkeys = split_for_mode(
            key, len(self.blocks) + 1, inference=inference
        )
        num_transform_keys = max(self._num_block_layers(), 1)
        transform_subkeys = (
            (None,) * num_transform_keys
            if token_transform_key is None
            else jr.split(token_transform_key, num_transform_keys)
        )

        if naflex is not None:
            coords, grid_shape, current_valid = naflex
            block_kwargs: dict | None = (
                _merge_naflex_attn_mask(kwargs, current_valid)
                if token_transform is None
                else None
            )
        else:
            coords = grid_shape = current_valid = None
            block_kwargs = kwargs

        if not self.blocks and token_transform is not None:
            prev_len = x.shape[0]
            x, _ = token_transform(
                x,
                rotary,
                0,
                H,
                W,
                transform_subkeys[0],
                inference,
            )
            if current_valid is not None:
                insert_index = int(getattr(token_transform, "insert_index", 0))
                current_valid = _extend_naflex_token_valid(
                    current_valid, x.shape[0] - prev_len, insert_index
                )
                x = jnp.where(current_valid[:, None], x, jnp.zeros_like(x))
            return x

        layer_index = 0
        for blk, key_block in zip(self.blocks, block_subkeys, strict=True):
            if self.local_pos_embed is not None and not inference:
                key_pos, key_rope = jr.split(key_pos, 2)
                if naflex is not None:
                    assert coords is not None and grid_shape is not None
                    rotary = self._naflex_rotary_factors(
                        coords, grid_shape, inference=False, key=key_rope
                    )
                else:
                    rotary = self._rotary_factors(H, W, inference=False, key=key_rope)

            if token_transform is None:
                assert block_kwargs is not None
                x = blk(
                    x,
                    rotary=rotary,
                    inference=inference,
                    key=key_block,
                    **block_kwargs,
                )
                continue

            blocks = blk.blocks
            num_blocks = 0 if blocks is None else len(blocks)
            key_down, *layer_subkeys = split_for_mode(
                key_block, num_blocks + 2, inference=inference
            )
            x = blk.posemb(x)
            if not blk.downsample_last and blk.downsample is not None:
                x = (
                    blk.downsample(x, inference=inference, key=key_down)
                    if blk.downsampler_needs_key
                    else blk.downsample(x)
                )
            if blocks is not None:
                for block, layer_key in zip(blocks, layer_subkeys, strict=False):
                    prev_len = x.shape[0]
                    x, rotary = token_transform(
                        x,
                        rotary,
                        layer_index,
                        H,
                        W,
                        transform_subkeys[layer_index],
                        inference,
                    )
                    if current_valid is not None:
                        if x.shape[0] != prev_len:
                            insert_index = int(
                                getattr(token_transform, "insert_index", 0)
                            )
                            current_valid = _extend_naflex_token_valid(
                                current_valid, x.shape[0] - prev_len, insert_index
                            )
                            block_kwargs = _merge_naflex_attn_mask(
                                kwargs, current_valid
                            )
                        elif block_kwargs is None:
                            block_kwargs = _merge_naflex_attn_mask(
                                kwargs, current_valid
                            )
                    assert block_kwargs is not None
                    x = block(
                        x,
                        rotary=rotary,
                        inference=inference,
                        key=layer_key,
                        **block_kwargs,
                    )
                    if current_valid is not None:
                        x = jnp.where(current_valid[:, None], x, jnp.zeros_like(x))
                    layer_index += 1
            if blk.downsample_last and blk.downsample is not None:
                x = (
                    blk.downsample(x, inference=inference, key=key_down)
                    if blk.downsampler_needs_key
                    else blk.downsample(x)
                )

        if current_valid is not None:
            x = jnp.where(current_valid[:, None], x, jnp.zeros_like(x))
        return x

    def _pool_naflex(
        self,
        x: Float[Array, "seqlen dim"],
        patch_valid: Array,
    ) -> Float[Array, "..."]:
        """Apply ``self.global_pool`` over valid NaFlex tokens only."""
        patch_end = x.shape[0] - self.num_suffix_tokens
        if not self.global_pool:
            token_valid = self._naflex_token_valid(patch_valid)
            return jnp.where(token_valid[:, None], x, jnp.zeros_like(x))

        if self.global_pool == "token":
            return x[0]

        patches = x[self.num_prefix_tokens : patch_end]
        acc_dtype = jnp.promote_types(patches.dtype, jnp.float32)
        valid_w = patch_valid.astype(acc_dtype)
        count = jnp.sum(valid_w)
        safe_count = jnp.maximum(count, jnp.asarray(1.0, dtype=acc_dtype))
        mean_f32 = (
            jnp.sum(patches.astype(acc_dtype) * valid_w[:, None], axis=0) / safe_count
        )

        if self.global_pool == "cls_patch_mean":
            if self.num_prefix_tokens < 1:
                raise ValueError(
                    "cls_patch_mean pooling requires at least one prefix token"
                )
            return jnp.concatenate([x[0], mean_f32.astype(x.dtype)], axis=0)

        if self.global_pool == "avg":
            return mean_f32.astype(x.dtype)

        if self.global_pool in ("max", "avgmax"):
            has_valid = jnp.any(patch_valid)
            # Double-where keeps -inf out of empty-mask forward and backward passes.
            safe_valid = jnp.where(has_valid, patch_valid, True)
            masked = jnp.where(
                safe_valid[:, None],
                patches.astype(acc_dtype),
                jnp.asarray(-jnp.inf, dtype=acc_dtype),
            )
            max_f32 = jnp.where(
                has_valid,
                jnp.max(masked, axis=0),
                jnp.zeros((patches.shape[-1],), dtype=acc_dtype),
            )
            if self.global_pool == "max":
                return max_f32.astype(x.dtype)
            return (jnp.asarray(0.5, dtype=acc_dtype) * (max_f32 + mean_f32)).astype(
                x.dtype
            )

        raise ValueError(f"Unknown pool type {self.global_pool}")

    def _num_block_layers(self) -> int:
        """Return the number of logical transformer layers across block chunks."""

        return count_chunk_blocks(self.blocks)

    def forward_features(
        self,
        x: Float[Array, "channels height width"] | NaFlexImage,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> dict:
        """Process features and return intermediate representations.

        Args:
            x: Input image tensor ``(C, H, W)`` or a :class:`NaFlexImage`
            inference: Whether to run stochastic layers in inference mode;
                True disables dropout and drop-path.
            key: PRNG key for random operations

        Returns:
            Dictionary containing:
                - x_norm_cls_token: Normalized class token
                - x_norm_reg_tokens: Normalized registration tokens
                - x_norm_patchtokens: Normalized patch tokens (padded NaFlex
                  slots are zeroed)
                - x_norm_suffix_tokens: Normalized tokens after the patches,
                  the ``feature_metadata`` ``suffix_tokens`` (ViT-5
                  registers, which ``x_norm_reg_tokens`` also holds); empty
                  for other layouts
                - x_prenorm: Pre-normalized features
        """
        patch_valid = (
            _validate_naflex_image(x)[3] if isinstance(x, NaFlexImage) else None
        )
        x = self.features(x, inference=inference, key=key, **kwargs)
        x_norm = jax.vmap(self.norm)(x)
        cls_offset = 1 if self.cls_token is not None else 0
        patch_end = x_norm.shape[0] - self.num_suffix_tokens
        reg_tokens = (
            x_norm[patch_end:]
            if self.num_suffix_tokens
            else x_norm[cls_offset : self.num_prefix_tokens]
        )
        patch_tokens = x_norm[self.num_prefix_tokens : patch_end]
        if patch_valid is not None:
            patch_tokens = jnp.where(
                patch_valid[:, None], patch_tokens, jnp.zeros_like(patch_tokens)
            )

        return {
            "x_norm_cls_token": x_norm[0] if self.cls_token is not None else None,
            "x_norm_reg_tokens": reg_tokens,
            "x_norm_patchtokens": patch_tokens,
            # The dict entries have the same shapes in either register order,
            # so pooling a dict without the model reads the order from here.
            "x_norm_suffix_tokens": x_norm[patch_end:],
            "x_prenorm": x,
        }

    def __call__(
        self,
        x: Float[Array, "channels height width"] | NaFlexImage,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> Float[Array, "num_classes"]:  # noqa: F821
        """Process input image through the full network.

        Args:
            x: Input image tensor ``(C, H, W)`` or a :class:`NaFlexImage`
            inference: Whether to run stochastic layers in inference mode;
                True disables dropout and drop-path.
            key: PRNG key for random operations

        Returns:
            Classification logits
        """
        patch_valid = (
            _validate_naflex_image(x)[3] if isinstance(x, NaFlexImage) else None
        )
        tokens = self.features(x, inference=inference, key=key, **kwargs)
        tokens = jax.vmap(self.norm)(tokens)
        if patch_valid is not None:
            pooled = self._pool_naflex(tokens, patch_valid)
        else:
            if self.global_pool:
                # Trailing registers are not patches; an empty pool keeps every
                # token, as timm's global_pool_nlc does.
                tokens = tokens[: tokens.shape[0] - self.num_suffix_tokens]
            pooled = pool_sd(
                tokens,
                num_prefix_tokens=self.num_prefix_tokens,
                pool_type=self.global_pool,
                reduce_include_prefix=False,
            )

        out = _apply_linear(self.head, pooled, key=key, inference=inference)
        if patch_valid is not None and not self.global_pool:
            token_valid = self._naflex_token_valid(patch_valid)
            out = jnp.where(token_valid[:, None], out, jnp.zeros_like(out))
        return out


_VIT_BASE_CFG: dict = {
    "img_size": 224,
    "in_channels": 3,
    "num_classes": 1000,
    "reg_tokens": 0,
    "use_mask_token": False,
    "dynamic_img_size": False,
    "act_layer": "gelu",
    # timm resample_abs_pos_embed defaults.
    "interpolate_antialias": True,
}
_DINOV2_BASE_CFG: dict = {
    "img_size": 518,
    "in_channels": 3,
    "patch_size": 14,
    "num_classes": 0,
    "use_mask_token": True,
    "init_values": 1e-5,
    "eps": 1e-6,
    "dynamic_img_size": False,
    "act_layer": "exactgelu",
    # Upstream hub defaults.
    "interpolate_antialias": False,
    "interpolate_offset": 0.1,
    # The constructor's token and position-table init defaults are DINOv2's
    # (models/vision_transformer.py at e1277af, lines 172-177).
}
# The upstream hub builders for the register variants interpolate differently.
_DINOV2_REG_BASE_CFG: dict = _DINOV2_BASE_CFG | {
    "interpolate_antialias": True,
    "interpolate_offset": 0.0,
}
_DINOV3_LOCAL_ROPE_CFG: dict = {
    "strategy": "period",
    "base": 100.0,
    "normalize_coords": "separate",
    "rescale_coords": 2.0,
    "dtype": jnp.float32,
    "periods_dtype": jnp.float32,
}
_DINOV3_BASE_CFG: dict = {
    "img_size": 224,
    "in_channels": 3,
    "patch_size": 16,
    "num_classes": 0,
    "use_mask_token": True,
    "use_global_pos_embed": False,
    "use_local_pos_embed": True,
    "local_pos_embed_config_patch": _DINOV3_LOCAL_ROPE_CFG,
    "reg_tokens": 4,
    # dinov3 models/vision_transformer.py (6876159) lines 182-188: class and
    # storage tokens ~ normal(std=0.02); EUPE (7319b8b) and LingBot-Vision
    # (151e463, vit.py lines 184-190) keep the same init.
    "cls_token_init_std": 0.02,
    "reg_tokens_init_std": 0.02,
    "init_values": 1e-5,
    "eps": 1e-5,
    "dynamic_img_size": True,
    "act_layer": "exactgelu",
}
_LINGBOT_BASE_CFG: dict = {
    "img_size": 512,
    "in_channels": 3,
    "patch_size": 16,
    "num_classes": 0,
    "use_mask_token": True,
    "use_global_pos_embed": False,
    "use_local_pos_embed": True,
    "local_pos_embed_config_patch": _DINOV3_LOCAL_ROPE_CFG,
    "reg_tokens": 4,
    "cls_token_init_std": 0.02,
    "reg_tokens_init_std": 0.02,
    "init_values": 1e-5,
    "eps": 1e-5,
    "dynamic_img_size": True,
    "act_layer": "exactgelu",
    "attn_layer": "maskedkeyattention",
    "global_pool": "token",
}
_EUPE_BASE_CFG: dict = {
    "img_size": 224,
    "in_channels": 3,
    "patch_size": 16,
    "num_classes": 0,
    "use_mask_token": True,
    "use_global_pos_embed": False,
    "use_local_pos_embed": True,
    # EUPE was trained with bfloat16 RoPE periods; its checkpoints store them
    # (as float32), and PyTorch loads them over its float32 periods. Only the
    # period values are rounded: the RoPE math stays float32 (``dtype``).
    "local_pos_embed_config_patch": {
        **_DINOV3_LOCAL_ROPE_CFG,
        "periods_dtype": jnp.bfloat16,
    },
    "reg_tokens": 4,
    "cls_token_init_std": 0.02,
    "reg_tokens_init_std": 0.02,
    "init_values": 1e-5,
    "eps": 1e-5,
    "dynamic_img_size": True,
    "act_layer": "exactgelu",
}
_SIGLIP2_BASE_CFG: dict = {
    "img_size": 384,
    "in_channels": 3,
    "patch_size": 16,
    "num_classes": 0,
    "use_mask_token": False,
    "reg_tokens": 0,
    "class_token": False,
    "global_pos_embed_cls": False,
    "init_values": None,
    "eps": 1e-6,
    "dynamic_img_size": False,
    "act_layer": "gelu",
    # Hugging Face SiglipVisionEmbeddings.interpolate_pos_encoding.
    "interpolate_antialias": False,
    # big_vision models/vit.py (7f662ce) line 49: learned posemb ~
    # normal(stddev=1/sqrt(width)), as Hugging Face SiglipPreTrainedModel does.
    "pos_embed_init_std": None,
    # Lines 66-69, 93-96, 212-214 and 270-272: xavier_uniform kernels with
    # normal(1e-6) MLP and zero attention biases, a lecun_normal patch
    # convolution and a zero head.
    "weight_init": "jax",
}
_TIPS_BASE_CFG: dict = {
    "in_channels": 3,
    "patch_size": 14,
    "num_classes": 0,
    "use_mask_token": True,
    "reg_tokens": 1,
    # The Scenic blocks have no layer scale (scenic/models/vit.py lines
    # 180-262); a scale of one keeps the port's layout with the same function,
    # as the port builds its encoder (pytorch/run_image_encoder_inference.py
    # line 105: init_values=1.0).
    "init_values": 1.0,
    "eps": 1e-6,
    "dynamic_img_size": False,
    "act_layer": "exactgelu",
    # TIPS builds its PyTorch encoder with bilinear, antialiased, offset-free
    # interpolation, like the bilinear jax.image.resize of its Scenic model.
    "interpolate_mode": "bilinear",
    "interpolate_antialias": True,
    # Init follows the Scenic code TIPS was trained with (bf10a73), not the
    # DINOv2 init_weights its PyTorch port copied: scenic/models/vit.py lines
    # 81-84 draw the position table from normal(1/sqrt(width)), and lines
    # 110-116 zero both class tokens (configs/tips_model_config.py line 68),
    # the second of which is the port's register token. The table is added to
    # the patches only (line 89, before the class tokens join at line 118), as
    # a zero class row does here.
    "pos_embed_init_std": None,
    "pos_embed_prefix_init_std": 0.0,
    "cls_token_init_std": 0.0,
    "reg_tokens_init_std": 0.0,
    # Lines 207-235 and 100-104: xavier_uniform kernels with normal(1e-6) MLP
    # and zero attention biases, and Flax's default lecun_normal convolution.
    "weight_init": "jax",
}
_VIT5_BASE_CFG: dict = {
    "img_size": 224,
    "in_channels": 3,
    "patch_size": 16,
    "num_classes": 1000,
    "reg_tokens": 4,
    # models_vit5.py (wangf3014/ViT-5 at b7b0796): tokens are [cls, patches,
    # registers] (lines 225-227) and the head reads the normed class token
    # (line 233).
    "reg_tokens_after_patches": True,
    "global_pool": "token",
    "class_token": True,
    "global_pos_embed_cls": False,  # APE on patches only (not CLS/reg)
    "global_pos_embed_reg": False,  # APE on patches only (not CLS/reg)
    "local_pos_embed_reg": True,  # registers get their own RoPE via CompositeVisionRoPE
    "use_mask_token": False,
    "dynamic_img_size": False,
    "use_global_pos_embed": True,  # learned APE
    "use_local_pos_embed": True,  # RoPE
    "local_pos_embed_config_patch": {
        "strategy": "mode",
        "freqs_for": "lang",
        "theta": 10000,
        "pt_seq_len": 14,  # = 224 // 16
    },
    "local_pos_embed_config_reg": {
        "strategy": "mode",
        "freqs_for": "lang",
        "theta": 100,  # reg_theta in PyTorch
        "pt_seq_len": 2,  # = int(sqrt(4))
    },
    "act_layer": "gelu",
    "norm_layer": "rmsnorm",
    "eps": 1e-6,
    "qkv_bias": False,
    "qk_norm": True,
    "init_values": 1e-4,  # layer scale
    # models_vit5.py lines 185-189: class token, position table and registers
    # ~ trunc_normal_(std=.02).
    "pos_embed_init_std": 0.02,
    "cls_token_init_std": 0.02,
    "reg_tokens_init_std": 0.02,
    # ViT-5 resizes its table only when loading a checkpoint, with plain bicubic.
    "interpolate_antialias": False,
}


_VIT_REGISTRY: dict[str, tuple[dict, dict]] = {
    # Standard ViT (Dosovitskiy et al. + DeiT-III Ti/S)
    "vit_tiny_patch16_224": (
        _VIT_BASE_CFG,
        {"dim": 192, "patch_size": 16, "num_heads": [3], "depths": [12]},
    ),
    "vit_tiny_patch32_224": (
        _VIT_BASE_CFG,
        {"dim": 192, "patch_size": 32, "num_heads": [3], "depths": [12]},
    ),
    "vit_small_patch16_224": (
        _VIT_BASE_CFG,
        {"dim": 384, "patch_size": 16, "num_heads": [6], "depths": [12]},
    ),
    "vit_small_patch32_224": (
        _VIT_BASE_CFG,
        {"dim": 384, "patch_size": 32, "num_heads": [6], "depths": [12]},
    ),
    "vit_base_patch16_224": (
        _VIT_BASE_CFG,
        {"dim": 768, "patch_size": 16, "num_heads": [12], "depths": [12]},
    ),
    "vit_base_patch32_224": (
        _VIT_BASE_CFG,
        {"dim": 768, "patch_size": 32, "num_heads": [12], "depths": [12]},
    ),
    "vit_large_patch16_224": (
        _VIT_BASE_CFG,
        {"dim": 1024, "patch_size": 16, "num_heads": [16], "depths": [24]},
    ),
    "vit_large_patch32_224": (
        _VIT_BASE_CFG,
        {"dim": 1024, "patch_size": 32, "num_heads": [16], "depths": [24]},
    ),
    "vit_huge_patch14_224": (
        _VIT_BASE_CFG,
        {"dim": 1280, "patch_size": 14, "num_heads": [16], "depths": [32]},
    ),
    "vit_huge_patch16_224": (
        _VIT_BASE_CFG,
        {"dim": 1280, "patch_size": 16, "num_heads": [16], "depths": [32]},
    ),
    # DINOv2
    "dinov2_vits14": (
        _DINOV2_BASE_CFG,
        {"dim": 384, "num_heads": [6], "depths": [12], "reg_tokens": 0},
    ),
    "dinov2_vits14_reg": (
        _DINOV2_REG_BASE_CFG,
        {"dim": 384, "num_heads": [6], "depths": [12], "reg_tokens": 4},
    ),
    "dinov2_vitb14": (
        _DINOV2_BASE_CFG,
        {"dim": 768, "num_heads": [12], "depths": [12], "reg_tokens": 0},
    ),
    "dinov2_vitb14_reg": (
        _DINOV2_REG_BASE_CFG,
        {"dim": 768, "num_heads": [12], "depths": [12], "reg_tokens": 4},
    ),
    "dinov2_vitl14": (
        _DINOV2_BASE_CFG,
        {"dim": 1024, "num_heads": [16], "depths": [24], "reg_tokens": 0},
    ),
    "dinov2_vitl14_reg": (
        _DINOV2_REG_BASE_CFG,
        {"dim": 1024, "num_heads": [16], "depths": [24], "reg_tokens": 4},
    ),
    "dinov2_vitg14": (
        _DINOV2_BASE_CFG,
        {
            "dim": 1536,
            "num_heads": [24],
            "depths": [40],
            "reg_tokens": 0,
            "ffn_layer": "swiglufused",
        },
    ),
    "dinov2_vitg14_reg": (
        _DINOV2_REG_BASE_CFG,
        {
            "dim": 1536,
            "num_heads": [24],
            "depths": [40],
            "reg_tokens": 4,
            "ffn_layer": "swiglufused",
        },
    ),
    # DINOv3 (LVD-1689M)
    "dinov3_vits16_pretrain_lvd1689m": (
        _DINOV3_BASE_CFG,
        {"dim": 384, "num_heads": 6, "depths": [12]},
    ),
    "dinov3_vits16plus_pretrain_lvd1689m": (
        _DINOV3_BASE_CFG,
        {
            "dim": 384,
            "num_heads": 6,
            "depths": [12],
            "mlp_ratio": 6.0,
            "ffn_layer": "swiglu",
        },
    ),
    "dinov3_vitb16_pretrain_lvd1689m": (
        _DINOV3_BASE_CFG,
        {"dim": 768, "num_heads": 12, "depths": [12]},
    ),
    "dinov3_vitl16_pretrain_lvd1689m": (
        _DINOV3_BASE_CFG,
        {"dim": 1024, "num_heads": 16, "depths": [24]},
    ),
    "dinov3_vith16plus_pretrain_lvd1689m": (
        _DINOV3_BASE_CFG,
        {
            "dim": 1280,
            "num_heads": 20,
            "depths": [32],
            "mlp_ratio": 6.0,
            "ffn_layer": "swiglu",
        },
    ),
    "dinov3_vit7b16_pretrain_lvd1689m": (
        _DINOV3_BASE_CFG,
        {
            "dim": 4096,
            "num_heads": 32,
            "depths": [40],
            "mlp_ratio": 3.0,
            "untie_global_and_local_cls_norm": True,
            "ffn_layer": "swiglu",
            "ffn_kwargs": {"align_to": 64},
            "qkv_bias": False,
        },
    ),
    # DINOv3 (SAT-493M)
    "dinov3_vitl16_pretrain_sat493m": (
        _DINOV3_BASE_CFG,
        {
            "dim": 1024,
            "num_heads": 16,
            "depths": [24],
            "untie_global_and_local_cls_norm": True,
        },
    ),
    "dinov3_vit7b16_pretrain_sat493m": (
        _DINOV3_BASE_CFG,
        {
            "dim": 4096,
            "num_heads": 32,
            "depths": [40],
            "mlp_ratio": 3.0,
            "untie_global_and_local_cls_norm": True,
            "ffn_layer": "swiglu",
            "ffn_kwargs": {"align_to": 64},
            "qkv_bias": False,
        },
    ),
    # LingBot-Vision
    "lingbot_vits16": (
        _LINGBOT_BASE_CFG,
        {"dim": 384, "num_heads": 6, "depths": [12]},
    ),
    "lingbot_vitb16": (
        _LINGBOT_BASE_CFG,
        {"dim": 768, "num_heads": 12, "depths": [12]},
    ),
    "lingbot_vitl16": (
        _LINGBOT_BASE_CFG,
        {"dim": 1024, "num_heads": 16, "depths": [24]},
    ),
    "lingbot_vitg16": (
        _LINGBOT_BASE_CFG,
        {
            "dim": 1536,
            "num_heads": 24,
            "depths": [40],
            "ffn_layer": "swiglu",
            "qkv_bias": False,
        },
    ),
    # EUPE
    "eupe_vitt16": (
        _EUPE_BASE_CFG,
        {"dim": 192, "num_heads": 3, "depths": [12]},
    ),
    "eupe_vits16": (
        _EUPE_BASE_CFG,
        {"dim": 384, "num_heads": 6, "depths": [12]},
    ),
    "eupe_vitb16": (
        _EUPE_BASE_CFG,
        {"dim": 768, "num_heads": 12, "depths": [12]},
    ),
    # SigLIP2
    "siglip2_vitb16_224": (
        _SIGLIP2_BASE_CFG,
        {"img_size": 224, "dim": 768, "num_heads": [12], "depths": [12]},
    ),
    "siglip2_vitb16_256": (
        _SIGLIP2_BASE_CFG,
        {"img_size": 256, "dim": 768, "num_heads": [12], "depths": [12]},
    ),
    "siglip2_vitb16_384": (
        _SIGLIP2_BASE_CFG,
        {"img_size": 384, "dim": 768, "num_heads": [12], "depths": [12]},
    ),
    "siglip2_vitb16_512": (
        _SIGLIP2_BASE_CFG,
        {"img_size": 512, "dim": 768, "num_heads": [12], "depths": [12]},
    ),
    "siglip2_vitb32_256": (
        _SIGLIP2_BASE_CFG,
        {
            "img_size": 256,
            "patch_size": 32,
            "dim": 768,
            "num_heads": [12],
            "depths": [12],
        },
    ),
    "siglip2_vitl16_256": (
        _SIGLIP2_BASE_CFG,
        {"img_size": 256, "dim": 1024, "num_heads": [16], "depths": [24]},
    ),
    "siglip2_vitl16_384": (
        _SIGLIP2_BASE_CFG,
        {"img_size": 384, "dim": 1024, "num_heads": [16], "depths": [24]},
    ),
    "siglip2_vitl16_512": (
        _SIGLIP2_BASE_CFG,
        {"img_size": 512, "dim": 1024, "num_heads": [16], "depths": [24]},
    ),
    "siglip2_vitso400m14_224": (
        _SIGLIP2_BASE_CFG,
        {
            "img_size": 224,
            "patch_size": 14,
            "dim": 1152,
            "num_heads": [16],
            "depths": [27],
            "mlp_ratio": 4304 / 1152,
        },
    ),
    "siglip2_vitso400m14_378": (
        _SIGLIP2_BASE_CFG,
        {
            "img_size": 378,
            "patch_size": 14,
            "dim": 1152,
            "num_heads": [16],
            "depths": [27],
            "mlp_ratio": 4304 / 1152,
        },
    ),
    "siglip2_vitso400m16_256": (
        _SIGLIP2_BASE_CFG,
        {
            "img_size": 256,
            "dim": 1152,
            "num_heads": [16],
            "depths": [27],
            "mlp_ratio": 4304 / 1152,
        },
    ),
    "siglip2_vitso400m16_384": (
        _SIGLIP2_BASE_CFG,
        {
            "img_size": 384,
            "dim": 1152,
            "num_heads": [16],
            "depths": [27],
            "mlp_ratio": 4304 / 1152,
        },
    ),
    "siglip2_vitso400m16_512": (
        _SIGLIP2_BASE_CFG,
        {
            "img_size": 512,
            "dim": 1152,
            "num_heads": [16],
            "depths": [27],
            "mlp_ratio": 4304 / 1152,
        },
    ),
    "siglip2_vitgiantopt16_256": (
        _SIGLIP2_BASE_CFG,
        {"img_size": 256, "dim": 1536, "num_heads": [16], "depths": [40]},
    ),
    "siglip2_vitgiantopt16_384": (
        _SIGLIP2_BASE_CFG,
        {"img_size": 384, "dim": 1536, "num_heads": [16], "depths": [40]},
    ),
    # TIPS
    "tips_vits14_hr": (
        _TIPS_BASE_CFG,
        {"img_size": 448, "dim": 384, "num_heads": [6], "depths": [12]},
    ),
    "tips_vitb14_hr": (
        _TIPS_BASE_CFG,
        {"img_size": 448, "dim": 768, "num_heads": [12], "depths": [12]},
    ),
    "tips_vitl14_hr": (
        _TIPS_BASE_CFG,
        {"img_size": 448, "dim": 1024, "num_heads": [16], "depths": [24]},
    ),
    "tips_vitso400m14_hr": (
        _TIPS_BASE_CFG,
        {
            "img_size": 448,
            "dim": 1152,
            "num_heads": [16],
            "depths": [27],
            "mlp_ratio": 4304 / 1152,
        },
    ),
    "tips_vitg14_lr": (
        _TIPS_BASE_CFG,
        {
            "img_size": 224,
            "dim": 1536,
            "num_heads": [24],
            "depths": [40],
            "ffn_layer": "swiglufused",
        },
    ),
    "tips_vitg14_hr": (
        _TIPS_BASE_CFG,
        {
            "img_size": 448,
            "dim": 1536,
            "num_heads": [24],
            "depths": [40],
            "ffn_layer": "swiglufused",
        },
    ),
    "vit5_small": (
        _VIT5_BASE_CFG,
        {"dim": 384, "num_heads": 6, "depths": [12]},
    ),
    "vit5_base": (
        _VIT5_BASE_CFG,
        {"dim": 768, "num_heads": 12, "depths": [12]},
    ),
    "vit5_large": (
        _VIT5_BASE_CFG,
        {"dim": 1024, "num_heads": 16, "depths": [24]},
    ),
    "vit5_xlarge": (
        _VIT5_BASE_CFG,
        {"dim": 1152, "num_heads": 16, "depths": [28]},
    ),
}


def _catalog_model_variants():
    """Derive the representative catalog entry from the ViT authority."""
    from meristax.catalog import (
        ModelInput,
        ModelProvenance,
        ModelVariant,
        PretrainedWeights,
    )

    variant = "dinov2_vits14_reg"
    base_cfg, variant_cfg = _VIT_REGISTRY[variant]
    cfg = base_cfg | variant_cfg
    return (
        ModelVariant(
            key=f"vision/{variant}",
            modality="vision",
            family="dinov2",
            variant=variant,
            model_registry_key="vit",
            constructor=f"{__name__}.{variant}",
            inputs=(
                ModelInput(
                    name="x",
                    shape=(cfg["in_channels"], cfg["img_size"], cfg["img_size"]),
                    axes=("channels", "height", "width"),
                    dtype="float32",
                    description=(
                        "One image; checkpoint-specific normalization is "
                        "caller-managed."
                    ),
                ),
            ),
            pretrained=PretrainedWeights.from_manifest(variant),
            provenance=ModelProvenance(
                conversion="models/torch_models.py",
                reference=(
                    "tests/data/reference_provenance.json#"
                    "dinov2_vits14_reg_reference.npz"
                ),
            ),
            notes=("Checkpoint availability does not trigger automatic downloading.",),
            field_status=(
                ("inputs", "complete"),
                ("pretrained", "complete"),
                ("provenance", "complete"),
                ("notes", "complete"),
            ),
        ),
    )


def _build_vit(
    variant: str,
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    **overrides,
) -> VisionTransformer:
    """Construct a :class:`VisionTransformer` from the unified registry and
    optionally load pretrained weights.

    Args:
        variant: A key in :data:`_VIT_REGISTRY`.
        pretrained: If ``True``, load the weights this release publishes for
            *variant*.
        inference_mode: Return the pretrained model in inference mode.
            Defaults to ``True``.
        key: PRNG key for parameter initialisation.  Defaults to
            ``PRNGKey(meristax.core.factory.DEFAULT_SEED)`` when ``None``.
        **overrides: The loading options of
            :func:`meristax.core.factory.build_model_variant` (``dtype``,
            ``device``, ``ignore_mismatched_head``, ``verify``, ``revision``,
            ``limits``), and extra keyword arguments merged into the model
            config, overriding stored defaults (e.g. ``num_classes=10``).

    Returns:
        A :class:`VisionTransformer` instance.

    Raises:
        KeyError: If *variant* is not found in the registry.
        ValueError: If *pretrained* is ``True`` and *variant* has no published
            checkpoint.
    """
    return build_model_variant(
        VisionTransformer,
        _VIT_REGISTRY,
        variant,
        pretrained=pretrained,
        inference_mode=inference_mode,
        key=key,
        pretrained_label="ViT",
        **overrides,
    )


def vit_tiny_patch16_224(**kwargs) -> VisionTransformer:
    """ViT-Ti/16 — 192-dim, 3 heads, 12 blocks, patch 16, 224*224."""
    return _build_vit("vit_tiny_patch16_224", **kwargs)


def vit_tiny_patch32_224(**kwargs) -> VisionTransformer:
    """ViT-Ti/32 — 192-dim, 3 heads, 12 blocks, patch 32, 224*224."""
    return _build_vit("vit_tiny_patch32_224", **kwargs)


def vit_small_patch16_224(**kwargs) -> VisionTransformer:
    """ViT-S/16 — 384-dim, 6 heads, 12 blocks, patch 16, 224*224."""
    return _build_vit("vit_small_patch16_224", **kwargs)


def vit_small_patch32_224(**kwargs) -> VisionTransformer:
    """ViT-S/32 — 384-dim, 6 heads, 12 blocks, patch 32, 224*224."""
    return _build_vit("vit_small_patch32_224", **kwargs)


def vit_base_patch16_224(**kwargs) -> VisionTransformer:
    """ViT-B/16 — 768-dim, 12 heads, 12 blocks, patch 16, 224*224."""
    return _build_vit("vit_base_patch16_224", **kwargs)


def vit_base_patch32_224(**kwargs) -> VisionTransformer:
    """ViT-B/32 — 768-dim, 12 heads, 12 blocks, patch 32, 224*224."""
    return _build_vit("vit_base_patch32_224", **kwargs)


def vit_large_patch16_224(**kwargs) -> VisionTransformer:
    """ViT-L/16 — 1024-dim, 16 heads, 24 blocks, patch 16, 224*224."""
    return _build_vit("vit_large_patch16_224", **kwargs)


def vit_large_patch32_224(**kwargs) -> VisionTransformer:
    """ViT-L/32 — 1024-dim, 16 heads, 24 blocks, patch 32, 224*224."""
    return _build_vit("vit_large_patch32_224", **kwargs)


def vit_huge_patch14_224(**kwargs) -> VisionTransformer:
    """ViT-H/14 — 1280-dim, 16 heads, 32 blocks, patch 14, 224*224."""
    return _build_vit("vit_huge_patch14_224", **kwargs)


def vit_huge_patch16_224(**kwargs) -> VisionTransformer:
    """ViT-H/16 — 1280-dim, 16 heads, 32 blocks, patch 16, 224*224."""
    return _build_vit("vit_huge_patch16_224", **kwargs)


def dinov2_vits14(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """DINOv2 ViT-S/14 (no register tokens)."""
    return _build_vit("dinov2_vits14", pretrained=pretrained, **kwargs)


def dinov2_vits14_reg(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """DINOv2 ViT-S/14 with 4 register tokens."""
    return _build_vit("dinov2_vits14_reg", pretrained=pretrained, **kwargs)


def dinov2_vitb14(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """DINOv2 ViT-B/14 (no register tokens)."""
    return _build_vit("dinov2_vitb14", pretrained=pretrained, **kwargs)


def dinov2_vitb14_reg(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """DINOv2 ViT-B/14 with 4 register tokens."""
    return _build_vit("dinov2_vitb14_reg", pretrained=pretrained, **kwargs)


def dinov2_vitl14(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """DINOv2 ViT-L/14 (no register tokens)."""
    return _build_vit("dinov2_vitl14", pretrained=pretrained, **kwargs)


def dinov2_vitl14_reg(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """DINOv2 ViT-L/14 with 4 register tokens."""
    return _build_vit("dinov2_vitl14_reg", pretrained=pretrained, **kwargs)


def dinov2_vitg14(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """DINOv2 ViT-g/14 (no register tokens)."""
    return _build_vit("dinov2_vitg14", pretrained=pretrained, **kwargs)


def dinov2_vitg14_reg(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """DINOv2 ViT-g/14 with 4 register tokens."""
    return _build_vit("dinov2_vitg14_reg", pretrained=pretrained, **kwargs)


def dinov3_vits16_pretrain_lvd1689m(
    pretrained: bool = False, **kwargs
) -> VisionTransformer:
    """DINOv3 ViT-S/16 (LVD-1689M)."""
    return _build_vit(
        "dinov3_vits16_pretrain_lvd1689m", pretrained=pretrained, **kwargs
    )


def dinov3_vits16plus_pretrain_lvd1689m(
    pretrained: bool = False, **kwargs
) -> VisionTransformer:
    """DINOv3 ViT-S/16+ with SwiGLU FFN (LVD-1689M)."""
    return _build_vit(
        "dinov3_vits16plus_pretrain_lvd1689m", pretrained=pretrained, **kwargs
    )


def dinov3_vitb16_pretrain_lvd1689m(
    pretrained: bool = False, **kwargs
) -> VisionTransformer:
    """DINOv3 ViT-B/16 (LVD-1689M)."""
    return _build_vit(
        "dinov3_vitb16_pretrain_lvd1689m", pretrained=pretrained, **kwargs
    )


def dinov3_vitl16_pretrain_lvd1689m(
    pretrained: bool = False, **kwargs
) -> VisionTransformer:
    """DINOv3 ViT-L/16 (LVD-1689M)."""
    return _build_vit(
        "dinov3_vitl16_pretrain_lvd1689m", pretrained=pretrained, **kwargs
    )


def dinov3_vith16plus_pretrain_lvd1689m(
    pretrained: bool = False, **kwargs
) -> VisionTransformer:
    """DINOv3 ViT-H/16+ with SwiGLU FFN (LVD-1689M)."""
    return _build_vit(
        "dinov3_vith16plus_pretrain_lvd1689m", pretrained=pretrained, **kwargs
    )


def dinov3_vit7b16_pretrain_lvd1689m(
    pretrained: bool = False, **kwargs
) -> VisionTransformer:
    """DINOv3 ViT-7B/16 with SwiGLU FFN (LVD-1689M)."""
    return _build_vit(
        "dinov3_vit7b16_pretrain_lvd1689m", pretrained=pretrained, **kwargs
    )


def dinov3_vitl16_pretrain_sat493m(
    pretrained: bool = False, **kwargs
) -> VisionTransformer:
    """DINOv3 ViT-L/16 (SAT-493M)."""
    return _build_vit("dinov3_vitl16_pretrain_sat493m", pretrained=pretrained, **kwargs)


def dinov3_vit7b16_pretrain_sat493m(
    pretrained: bool = False, **kwargs
) -> VisionTransformer:
    """DINOv3 ViT-7B/16 with SwiGLU FFN (SAT-493M)."""
    return _build_vit(
        "dinov3_vit7b16_pretrain_sat493m", pretrained=pretrained, **kwargs
    )


def lingbot_vits16(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """LingBot-Vision Small backbone with 16-pixel patches."""
    return _build_vit("lingbot_vits16", pretrained=pretrained, **kwargs)


def lingbot_vitb16(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """LingBot-Vision Base backbone with 16-pixel patches."""
    return _build_vit("lingbot_vitb16", pretrained=pretrained, **kwargs)


def lingbot_vitl16(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """LingBot-Vision Large backbone with 16-pixel patches."""
    return _build_vit("lingbot_vitl16", pretrained=pretrained, **kwargs)


def lingbot_vitg16(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """LingBot-Vision Giant backbone with SwiGLU feed-forward layers."""
    return _build_vit("lingbot_vitg16", pretrained=pretrained, **kwargs)


def eupe_vitt16(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """EUPE ViT-T/16 (vit_tiny)."""
    return _build_vit("eupe_vitt16", pretrained=pretrained, **kwargs)


def eupe_vits16(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """EUPE ViT-S/16 (vit_small)."""
    return _build_vit("eupe_vits16", pretrained=pretrained, **kwargs)


def eupe_vitb16(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """EUPE ViT-B/16 (vit_base)."""
    return _build_vit("eupe_vitb16", pretrained=pretrained, **kwargs)


def siglip2_vitb16_224(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-B/16 at 224*224."""
    return _build_vit("siglip2_vitb16_224", pretrained=pretrained, **kwargs)


def siglip2_vitb16_256(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-B/16 at 256*256."""
    return _build_vit("siglip2_vitb16_256", pretrained=pretrained, **kwargs)


def siglip2_vitb16_384(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-B/16 at 384*384."""
    return _build_vit("siglip2_vitb16_384", pretrained=pretrained, **kwargs)


def siglip2_vitb16_512(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-B/16 at 512*512."""
    return _build_vit("siglip2_vitb16_512", pretrained=pretrained, **kwargs)


def siglip2_vitb32_256(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-B/32 at 256*256."""
    return _build_vit("siglip2_vitb32_256", pretrained=pretrained, **kwargs)


def siglip2_vitl16_256(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-L/16 at 256*256."""
    return _build_vit("siglip2_vitl16_256", pretrained=pretrained, **kwargs)


def siglip2_vitl16_384(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-L/16 at 384*384."""
    return _build_vit("siglip2_vitl16_384", pretrained=pretrained, **kwargs)


def siglip2_vitl16_512(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-L/16 at 512*512."""
    return _build_vit("siglip2_vitl16_512", pretrained=pretrained, **kwargs)


def siglip2_vitso400m14_224(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-SO400M/14 at 224*224."""
    return _build_vit("siglip2_vitso400m14_224", pretrained=pretrained, **kwargs)


def siglip2_vitso400m14_378(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-SO400M/14 at 378*378."""
    return _build_vit("siglip2_vitso400m14_378", pretrained=pretrained, **kwargs)


def siglip2_vitso400m16_256(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-SO400M/16 at 256*256."""
    return _build_vit("siglip2_vitso400m16_256", pretrained=pretrained, **kwargs)


def siglip2_vitso400m16_384(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-SO400M/16 at 384*384."""
    return _build_vit("siglip2_vitso400m16_384", pretrained=pretrained, **kwargs)


def siglip2_vitso400m16_512(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-SO400M/16 at 512*512."""
    return _build_vit("siglip2_vitso400m16_512", pretrained=pretrained, **kwargs)


def siglip2_vitgiantopt16_256(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-giantopt/16 at 256*256."""
    return _build_vit("siglip2_vitgiantopt16_256", pretrained=pretrained, **kwargs)


def siglip2_vitgiantopt16_384(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """SigLIP2 ViT-giantopt/16 at 384*384."""
    return _build_vit("siglip2_vitgiantopt16_384", pretrained=pretrained, **kwargs)


def tips_vits14_hr(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """TIPS ViT-S/14 high-res (448*448)."""
    return _build_vit("tips_vits14_hr", pretrained=pretrained, **kwargs)


def tips_vitb14_hr(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """TIPS ViT-B/14 high-res (448*448)."""
    return _build_vit("tips_vitb14_hr", pretrained=pretrained, **kwargs)


def tips_vitl14_hr(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """TIPS ViT-L/14 high-res (448*448)."""
    return _build_vit("tips_vitl14_hr", pretrained=pretrained, **kwargs)


def tips_vitso400m14_hr(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """TIPS ViT-SO400M/14 high-res (448*448)."""
    return _build_vit("tips_vitso400m14_hr", pretrained=pretrained, **kwargs)


def tips_vitg14_lr(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """TIPS ViT-g/14 low-res (224*224)."""
    return _build_vit("tips_vitg14_lr", pretrained=pretrained, **kwargs)


def tips_vitg14_hr(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """TIPS ViT-g/14 high-res (448*448)."""
    return _build_vit("tips_vitg14_hr", pretrained=pretrained, **kwargs)


def vit5_small(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """ViT5-S/16 — 384-dim, 6 heads, 12 blocks, 4 registers, RoPE + APE."""
    return _build_vit("vit5_small", pretrained=pretrained, **kwargs)


def vit5_base(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """ViT5-B/16 — 768-dim, 12 heads, 12 blocks, 4 registers, RoPE + APE."""
    return _build_vit("vit5_base", pretrained=pretrained, **kwargs)


def vit5_large(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """ViT5-L/16 — 1024-dim, 16 heads, 24 blocks, 4 registers, RoPE + APE."""
    return _build_vit("vit5_large", pretrained=pretrained, **kwargs)


def vit5_xlarge(pretrained: bool = False, **kwargs) -> VisionTransformer:
    """ViT5-XL/16 — 1152-dim, 16 heads, 28 blocks, 4 registers, RoPE + APE."""
    return _build_vit("vit5_xlarge", pretrained=pretrained, **kwargs)
