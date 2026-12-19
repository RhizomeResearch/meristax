"""Composite EmbeddingGemma 2 multimodal model and selective-modality factory."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.typing import DTypeLike
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray, UInt8

from meristax import _hub
from meristax.core._prng import split_optional_key
from meristax.core.factory import DEFAULT_SEED
from meristax.core.parameters import tagged
from meristax.multimodal.preprocessing import EmbeddingGemma2Input
from meristax.registry import register_model

from .audio import EmbeddingGemma2AudioTower
from .text import EmbeddingGemma2TextModel, _check_inference_flag
from .vision import EmbeddingGemma2VisionTower

if TYPE_CHECKING:
    from meristax._checkpoint_limits import CheckpointLimits
    from meristax._hub import VerifyMode
    from meristax.serialization import Placement
    from meristax.training.config import FeatureSpec

__all__ = [
    "EmbeddingGemma2",
    "embeddinggemma2",
]

_CANONICAL_MODALITIES = ("text", "vision", "audio")
_COMPONENT_VARIANTS = {
    "text": "embeddinggemma2_text",
    "vision": "embeddinggemma2_vision_tower",
    "audio": "embeddinggemma2_audio_tower",
}


def _normalize_modalities(modalities: Sequence[str]) -> tuple[str, ...]:
    if isinstance(modalities, (str, bytes)):
        raise ValueError(
            "modalities must be a sequence of modality names such as "
            "('text',) or ('text', 'vision', 'audio'), not a bare string."
        )
    if not isinstance(modalities, Sequence):
        raise ValueError(
            "modalities must be a sequence of modality names from "
            f"{_CANONICAL_MODALITIES}, got {type(modalities).__name__}."
        )
    items = list(modalities)
    if not items:
        raise ValueError(
            f"modalities cannot be empty; include at least 'text' from {_CANONICAL_MODALITIES}."
        )
    unknown = [m for m in items if m not in _CANONICAL_MODALITIES]
    if unknown:
        extra = ""
        if "video" in unknown:
            extra = " Video reuses 'vision' (and optionally 'audio')."
        raise ValueError(
            f"Unknown modality name(s): {unknown}. Expected a subset of "
            f"{_CANONICAL_MODALITIES}.{extra}"
        )
    mod_set = set(items)
    if "text" not in mod_set:
        raise ValueError(
            "modalities must include 'text' because the text backbone fuses "
            f"all modalities; got {tuple(items)!r}."
        )
    return tuple(m for m in _CANONICAL_MODALITIES if m in mod_set)


def _compact_soft_tokens(embeds: jax.Array, mask: jax.Array | None) -> jax.Array:
    """Compact valid 2D or 3D soft tokens contiguously to the front in O(M)."""
    if embeds.ndim == 3:
        flat_embeds = embeds.reshape(-1, embeds.shape[-1])
        flat_mask = (
            None if mask is None else jnp.asarray(mask, dtype=jnp.bool_).reshape(-1)
        )
    elif embeds.ndim == 2:
        flat_embeds = embeds
        flat_mask = None if mask is None else jnp.asarray(mask, dtype=jnp.bool_)
    else:
        raise ValueError(
            f"Soft-token embeddings must be 2D (M, D) or 3D (K, S, D), got {embeds.shape}."
        )
    if flat_mask is None:
        return flat_embeds
    if flat_mask.shape != (flat_embeds.shape[0],):
        raise ValueError(
            f"Soft-token mask shape {flat_mask.shape} does not match flattened "
            f"embedding count {flat_embeds.shape[0]}."
        )
    m = flat_embeds.shape[0]
    if m == 0:
        return flat_embeds
    dest = jnp.where(flat_mask, jnp.cumsum(flat_mask, dtype=jnp.int32) - 1, m)
    masked_embeds = jnp.where(
        flat_mask[:, None], flat_embeds, jnp.zeros_like(flat_embeds)
    )
    buf = jnp.zeros((m + 1, flat_embeds.shape[-1]), dtype=flat_embeds.dtype)
    return buf.at[dest].add(masked_embeds)[:m]


def _splice_soft_tokens(
    inputs_embeds: jax.Array,
    slot_mask: jax.Array,
    soft_tokens: jax.Array,
) -> jax.Array:
    """Splice compacted soft tokens into placeholder slots via clamped prefix sum."""
    m = soft_tokens.shape[0]
    if m == 0:
        return inputs_embeds
    idx = jnp.clip(jnp.cumsum(slot_mask, dtype=jnp.int32) - 1, 0, m - 1)
    gathered = soft_tokens[idx].astype(inputs_embeds.dtype)
    return jnp.where(slot_mask[:, None], gathered, inputs_embeds)


@register_model("embeddinggemma2", modality="multimodal")
class EmbeddingGemma2(eqx.Module):
    """Fused multimodal EmbeddingGemma 2 model (text + optional vision & audio)."""

    text_model: EmbeddingGemma2TextModel = tagged("multimodal.text")
    vision_tower: EmbeddingGemma2VisionTower | None = tagged(
        "multimodal.vision", default=None
    )
    audio_tower: EmbeddingGemma2AudioTower | None = tagged(
        "multimodal.audio", default=None
    )

    image_token_id: int = eqx.field(static=True, default=258880)
    audio_token_id: int = eqx.field(static=True, default=258881)
    video_token_id: int = eqx.field(static=True, default=258884)
    pad_token_id: int = eqx.field(static=True, default=0)

    def __init__(
        self,
        text_config: Mapping[str, Any] | None = None,
        vision_config: Mapping[str, Any] | None = None,
        audio_config: Mapping[str, Any] | None = None,
        *,
        image_token_id: int = 258880,
        audio_token_id: int = 258881,
        video_token_id: int = 258884,
        pad_token_id: int = 0,
        key: PRNGKeyArray,
    ) -> None:
        k_text, k_vision, k_audio = jr.split(key, 3)
        t_cfg = dict(text_config) if text_config is not None else {}
        self.text_model = EmbeddingGemma2TextModel(**t_cfg, key=k_text)

        if vision_config is not None:
            v_cfg = dict(vision_config)
            v_cfg.setdefault("out_dim", self.text_model.dim)
            if int(v_cfg["out_dim"]) != self.text_model.dim:
                raise ValueError(
                    f"vision_config['out_dim'] ({v_cfg['out_dim']}) must match "
                    f"text_model.dim ({self.text_model.dim})."
                )
            self.vision_tower = EmbeddingGemma2VisionTower(**v_cfg, key=k_vision)
        else:
            self.vision_tower = None

        if audio_config is not None:
            a_cfg = dict(audio_config)
            a_cfg.setdefault("out_dim", self.text_model.dim)
            if int(a_cfg["out_dim"]) != self.text_model.dim:
                raise ValueError(
                    f"audio_config['out_dim'] ({a_cfg['out_dim']}) must match "
                    f"text_model.dim ({self.text_model.dim})."
                )
            self.audio_tower = EmbeddingGemma2AudioTower(**a_cfg, key=k_audio)
        else:
            self.audio_tower = None

        self.image_token_id = int(image_token_id)
        self.audio_token_id = int(audio_token_id)
        self.video_token_id = int(video_token_id)
        self.pad_token_id = int(pad_token_id)

    @property
    def modalities(self) -> tuple[str, ...]:
        active = ["text"]
        if self.vision_tower is not None:
            active.append("vision")
        if self.audio_tower is not None:
            active.append("audio")
        return tuple(active)

    @property
    def model_config(self) -> dict[str, Any]:
        return {
            "text_config": self.text_model.model_config,
            "vision_config": (
                None if self.vision_tower is None else self.vision_tower.model_config
            ),
            "audio_config": (
                None if self.audio_tower is None else self.audio_tower.model_config
            ),
            "image_token_id": self.image_token_id,
            "audio_token_id": self.audio_token_id,
            "video_token_id": self.video_token_id,
            "pad_token_id": self.pad_token_id,
        }

    def default_feature_spec(self) -> FeatureSpec:
        from meristax.training.config import FeatureSpec

        return FeatureSpec("__call__", "BC", "all", None)

    def _require_vision_tower(self) -> EmbeddingGemma2VisionTower:
        if self.vision_tower is None:
            raise ValueError(
                "Vision/video inputs require the vision tower, which is not loaded. "
                "Reload with `embeddinggemma2(pretrained=True, modalities=('text', 'vision'))` "
                "or `modalities=('text', 'vision', 'audio')`."
            )
        return self.vision_tower

    def _require_audio_tower(self) -> EmbeddingGemma2AudioTower:
        if self.audio_tower is None:
            raise ValueError(
                "Audio inputs require the audio tower, which is not loaded. "
                "Reload with `embeddinggemma2(pretrained=True, modalities=('text', 'audio'))` "
                "or `modalities=('text', 'vision', 'audio')`."
            )
        return self.audio_tower

    def encode_vision(
        self,
        pixel_values: UInt8[Array, "N P"] | Float[Array, "N P"],
        pixel_position_ids: Int[Array, "N 2"],
        *,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "S_max D"]:
        """Encode one image or video frame into projected soft tokens."""
        tower = self._require_vision_tower()
        return tower(
            pixel_values,
            pixel_position_ids,
            checkpoint=checkpoint,
            key=key,
            inference=inference,
        )

    def encode_audio(
        self,
        audio_features: Float[Array, "T F"],
        audio_mask: Bool[Array, " T"],
        *,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "A_out D"]:
        """Encode one audio spectrogram clip into projected soft tokens."""
        tower = self._require_audio_tower()
        return tower(
            audio_features,
            audio_mask,
            checkpoint=checkpoint,
            key=key,
            inference=inference,
        )

    @staticmethod
    def _map_media_items(
        tower: Callable[..., jax.Array],
        first: jax.Array,
        second: jax.Array,
        *,
        batch_size: int | None = None,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        _check_inference_flag(inference)
        if key is not None and inference is not True:
            item_keys = jr.split(key, first.shape[0])

            def run_keyed(
                item: tuple[jax.Array, jax.Array, PRNGKeyArray],
            ) -> jax.Array:
                a, b, k = item
                return tower(a, b, checkpoint=checkpoint, key=k, inference=inference)

            body = jax.checkpoint(run_keyed) if inference is False else run_keyed
            return jax.lax.map(body, (first, second, item_keys), batch_size=batch_size)

        def run_unkeyed(item: tuple[jax.Array, jax.Array]) -> jax.Array:
            a, b = item
            return tower(a, b, checkpoint=checkpoint, key=None, inference=inference)

        body = jax.checkpoint(run_unkeyed) if inference is False else run_unkeyed
        return jax.lax.map(body, (first, second), batch_size=batch_size)

    def _encode_vision_frames(
        self,
        pixel_values: UInt8[Array, "K N P"] | Float[Array, "K N P"],
        pixel_position_ids: Int[Array, "K N 2"],
        *,
        frame_chunk_size: int | None = None,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> tuple[Float[Array, "K S_max D"], Bool[Array, "K S_max"]]:
        tower = self._require_vision_tower()
        if frame_chunk_size is not None and (
            isinstance(frame_chunk_size, bool)
            or not isinstance(frame_chunk_size, int)
            or frame_chunk_size <= 0
        ):
            raise ValueError(
                f"frame_chunk_size must be a positive integer or None, got {frame_chunk_size!r}."
            )
        embeds = self._map_media_items(
            tower,
            pixel_values,
            pixel_position_ids,
            batch_size=frame_chunk_size,
            checkpoint=checkpoint,
            key=key,
            inference=inference,
        )
        soft_mask = jax.vmap(tower.soft_token_mask)(pixel_position_ids)
        return embeds, soft_mask

    def _encode_audio_clips(
        self,
        audio_features: Float[Array, "A T F"],
        audio_mask: Bool[Array, "A T"],
        *,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> tuple[Float[Array, "A A_out D"], Bool[Array, "A A_out"]]:
        tower = self._require_audio_tower()
        embeds = self._map_media_items(
            tower,
            audio_features,
            audio_mask,
            checkpoint=checkpoint,
            key=key,
            inference=inference,
        )
        soft_mask = jax.vmap(tower.soft_token_mask)(audio_mask)
        return embeds, soft_mask

    def _fuse_features(
        self,
        input_ids: Int[Array, " L"],
        attention_mask: Bool[Array, " L"],
        vision_embeds: Float[Array, "... D"] | None = None,
        video_embeds: Float[Array, "... D"] | None = None,
        audio_embeds: Float[Array, "... D"] | None = None,
        *,
        vision_mask: Bool[Array, ...] | None = None,
        video_mask: Bool[Array, ...] | None = None,
        audio_mask: Bool[Array, ...] | None = None,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "L embedding_dim"]:
        image_slots = input_ids == self.image_token_id
        video_slots = input_ids == self.video_token_id
        audio_slots = input_ids == self.audio_token_id
        mm_slots = image_slots | video_slots | audio_slots

        safe_ids = jnp.where(mm_slots, self.pad_token_id, input_ids)
        inputs_embeds = self.text_model.embed_tokens(safe_ids)

        if vision_embeds is not None:
            compacted = _compact_soft_tokens(vision_embeds, vision_mask)
            inputs_embeds = _splice_soft_tokens(inputs_embeds, image_slots, compacted)
        if video_embeds is not None:
            compacted = _compact_soft_tokens(video_embeds, video_mask)
            inputs_embeds = _splice_soft_tokens(inputs_embeds, video_slots, compacted)
        if audio_embeds is not None:
            compacted = _compact_soft_tokens(audio_embeds, audio_mask)
            inputs_embeds = _splice_soft_tokens(inputs_embeds, audio_slots, compacted)

        return self.text_model.features(
            inputs_embeds,
            attention_mask,
            checkpoint=checkpoint,
            key=key,
            inference=inference,
        )

    def encode_with_embeds(
        self,
        input_ids: Int[Array, " L"],
        attention_mask: Bool[Array, " L"],
        vision_embeds: Float[Array, "... D"] | None = None,
        video_embeds: Float[Array, "... D"] | None = None,
        audio_embeds: Float[Array, "... D"] | None = None,
        *,
        vision_mask: Bool[Array, ...] | None = None,
        video_mask: Bool[Array, ...] | None = None,
        audio_mask: Bool[Array, ...] | None = None,
        truncate_dim: int | None = None,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, " D"]:
        """Fuse pre-encoded soft tokens with text tokens and return the L2-normalized embedding."""
        token_features = self._fuse_features(
            input_ids,
            attention_mask,
            vision_embeds=vision_embeds,
            video_embeds=video_embeds,
            audio_embeds=audio_embeds,
            vision_mask=vision_mask,
            video_mask=video_mask,
            audio_mask=audio_mask,
            checkpoint=checkpoint,
            key=key,
            inference=inference,
        )
        return self.text_model.pool_and_normalize(
            token_features, attention_mask, truncate_dim=truncate_dim
        )

    def encode_text(
        self,
        input_ids: Int[Array, " L"],
        attention_mask: Bool[Array, " L"],
        *,
        truncate_dim: int | None = None,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, " D"]:
        """Encode a text-only sequence into an L2-normalized embedding."""
        return self.encode_with_embeds(
            input_ids,
            attention_mask,
            truncate_dim=truncate_dim,
            checkpoint=checkpoint,
            key=key,
            inference=inference,
        )

    def features(
        self,
        inputs: EmbeddingGemma2Input,
        *,
        frame_chunk_size: int | None = None,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "L embedding_dim"]:
        """Run full multimodal forward and return projected token features ``(L, embedding_dim)``."""
        k_img, k_vid, k_aud, k_text = split_optional_key(key, 4, inference=inference)

        vision_embeds = vision_mask = None
        if inputs.pixel_values is not None:
            if inputs.image_position_ids is None:
                raise ValueError(
                    "inputs.image_position_ids is required when inputs.pixel_values is provided."
                )
            vision_embeds, vision_mask = self._encode_vision_frames(
                inputs.pixel_values,
                inputs.image_position_ids,
                frame_chunk_size=frame_chunk_size,
                checkpoint=checkpoint,
                key=k_img,
                inference=inference,
            )

        video_embeds = video_mask = None
        if inputs.video_pixel_values is not None:
            if inputs.video_position_ids is None:
                raise ValueError(
                    "inputs.video_position_ids is required when inputs.video_pixel_values is provided."
                )
            video_embeds, video_mask = self._encode_vision_frames(
                inputs.video_pixel_values,
                inputs.video_position_ids,
                frame_chunk_size=frame_chunk_size,
                checkpoint=checkpoint,
                key=k_vid,
                inference=inference,
            )

        audio_embeds = audio_soft_mask = None
        if inputs.audio_features is not None:
            if inputs.audio_mask is None:
                raise ValueError(
                    "inputs.audio_mask is required when inputs.audio_features is provided."
                )
            audio_embeds, audio_soft_mask = self._encode_audio_clips(
                inputs.audio_features,
                inputs.audio_mask,
                checkpoint=checkpoint,
                key=k_aud,
                inference=inference,
            )

        return self._fuse_features(
            inputs.input_ids,
            inputs.attention_mask,
            vision_embeds=vision_embeds,
            video_embeds=video_embeds,
            audio_embeds=audio_embeds,
            vision_mask=vision_mask,
            video_mask=video_mask,
            audio_mask=audio_soft_mask,
            checkpoint=checkpoint,
            key=k_text,
            inference=inference,
        )

    def __call__(
        self,
        inputs: EmbeddingGemma2Input,
        *,
        truncate_dim: int | None = None,
        frame_chunk_size: int | None = None,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, " D"]:
        token_features = self.features(
            inputs,
            frame_chunk_size=frame_chunk_size,
            checkpoint=checkpoint,
            key=key,
            inference=inference,
        )
        return self.text_model.pool_and_normalize(
            token_features, inputs.attention_mask, truncate_dim=truncate_dim
        )


def embeddinggemma2(
    pretrained: bool = False,
    *,
    modalities: Sequence[str] = ("text", "vision", "audio"),
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    dtype: DTypeLike | None = None,
    device: Placement | None = None,
    verify: VerifyMode | None = None,
    revision: str | None = None,
    limits: CheckpointLimits | None = None,
    **overrides: Any,
) -> EmbeddingGemma2:
    """Build or load EmbeddingGemma 2 with selective modality towers."""
    active = _normalize_modalities(modalities)
    if dtype is not None and jnp.dtype(dtype) == jnp.float16:
        raise ValueError(
            "dtype=jnp.float16 is unsupported for EmbeddingGemma 2 because "
            "activations overflow to NaN; use jnp.bfloat16 or jnp.float32."
        )

    if pretrained:
        if overrides:
            names = ", ".join(sorted(overrides))
            raise ValueError(
                "Pretrained EmbeddingGemma 2 variants do not accept configuration "
                f"overrides; got: {names}."
            )
        published = _hub.load_manifest()["models"]
        missing = [
            _COMPONENT_VARIANTS[mod]
            for mod in active
            if _COMPONENT_VARIANTS[mod] not in published
        ]
        if missing:
            raise ValueError(
                f"{_hub.not_published(missing[0])} EmbeddingGemma 2 pretrained "
                f"component(s) not published: {', '.join(missing)}."
            )
    else:
        load_options = {
            "dtype": dtype is not None,
            "device": device is not None,
            "verify": verify is not None,
            "revision": revision is not None,
            "limits": limits is not None,
        }
        given = [name for name, is_given in load_options.items() if is_given]
        if given:
            raise ValueError(
                f"Loading options ({', '.join(given)}) need pretrained=True."
            )

    model_key = jr.PRNGKey(DEFAULT_SEED) if key is None else key

    if not pretrained:
        for mod, cfg_key in (("vision", "vision_config"), ("audio", "audio_config")):
            if cfg_key not in overrides:
                continue
            override_val = overrides[cfg_key]
            if mod not in active and override_val is not None:
                raise ValueError(
                    f"{cfg_key} cannot be set when {mod!r} is excluded from "
                    f"modalities={active!r}."
                )
            if mod in active and override_val is None:
                raise ValueError(
                    f"{cfg_key} cannot be None when {mod!r} is included in "
                    f"modalities={active!r}."
                )
        cfg: dict[str, Any] = {
            "text_config": {},
            "vision_config": {} if "vision" in active else None,
            "audio_config": {} if "audio" in active else None,
        }
        cfg.update(overrides)
        return EmbeddingGemma2(**cfg, key=model_key)

    from meristax.serialization import _load_built_components

    k_text, k_vision, k_audio = jr.split(model_key, 3)
    components: list[tuple[Callable[[], eqx.Module], str]] = [
        (
            lambda: EmbeddingGemma2(
                text_config={},
                vision_config=None,
                audio_config=None,
                key=k_text,
            ),
            _COMPONENT_VARIANTS["text"],
        )
    ]
    if "vision" in active:
        components.append(
            (
                lambda: EmbeddingGemma2VisionTower(key=k_vision),
                _COMPONENT_VARIANTS["vision"],
            )
        )
    if "audio" in active:
        components.append(
            (
                lambda: EmbeddingGemma2AudioTower(key=k_audio),
                _COMPONENT_VARIANTS["audio"],
            )
        )

    loaded = _load_built_components(
        components,
        revision=revision,
        verify=verify,
        limits=limits,
        inference_mode=inference_mode,
        dtype=dtype,
        device=device,
        ignore_mismatched_head=False,
    )
    model = cast(EmbeddingGemma2, loaded[0])
    cursor = 1
    if "vision" in active:
        vision_tower = cast(EmbeddingGemma2VisionTower, loaded[cursor])
        cursor += 1
        model = eqx.tree_at(
            lambda m: m.vision_tower,
            model,
            vision_tower,
            is_leaf=lambda x: x is None,
        )
    if "audio" in active:
        audio_tower = cast(EmbeddingGemma2AudioTower, loaded[cursor])
        model = eqx.tree_at(
            lambda m: m.audio_tower,
            model,
            audio_tower,
            is_leaf=lambda x: x is None,
        )
    return model
