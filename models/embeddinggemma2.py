"""Convert google/embeddinggemma-2 to native bfloat16 Meristax component checkpoints."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    # Import siblings as ``models.*`` from the root, not ``models/`` itself,
    # where ``models/ast.py`` would shadow the standard library's ``ast``.
    sys.path[0] = str(ROOT)

import argparse
from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from models._conversion import (
    Tolerance,
    add_output_arguments,
    pending_variants,
    resolved_path,
    save_converted,
    to_numpy,
    verify_upstream,
)

from meristax.multimodal.models.embeddinggemma2.audio import EmbeddingGemma2AudioTower
from meristax.multimodal.models.embeddinggemma2.model import EmbeddingGemma2
from meristax.multimodal.models.embeddinggemma2.vision import EmbeddingGemma2VisionTower
from meristax.multimodal.preprocessing import (
    EmbeddingGemma2Input,
    EmbeddingGemma2PreprocessingSpec,
    prepare_input,
    preprocess_video,
)

UPSTREAM_REPO = "google/embeddinggemma-2"
UPSTREAM_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
UPSTREAM_WEIGHTS_FILE = "model.safetensors"
UPSTREAM_TOKENIZER_FILE = "tokenizer.json"
UPSTREAM_WEIGHTS_SHA256 = (
    "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"
)
UPSTREAM_TOKENIZER_SHA256 = (
    "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"
)
VARIANTS = (
    "embeddinggemma2_text",
    "embeddinggemma2_vision_tower",
    "embeddinggemma2_audio_tower",
)
FLOAT32_TOLERANCE = Tolerance(max_mean_absolute_error=1e-4)
BFLOAT16_TOLERANCE = Tolerance(max_mean_absolute_error=5e-3)
BFLOAT16_MIN_COSINE = 0.999


def _text_key_map(meristax_path: str) -> str:
    if not meristax_path.startswith("text_model."):
        raise KeyError(f"Unexpected text checkpoint leaf path: {meristax_path}")
    sub = meristax_path.removeprefix("text_model.")
    direct = {
        "token_embedding.weight": "language_model.embed_tokens.weight",
        "ple.proj.weight": "language_model.ple.per_layer_model_projection.weight",
        "ple.norm.weight": "language_model.ple.per_layer_projection_norm.weight",
        "norm.weight": "language_model.norm.weight",
        "embedding_projection.weight": "language_model.embedding_projection.weight",
    }
    if sub in direct:
        return direct[sub]
    if sub.startswith("blocks."):
        parts = sub.split(".")
        idx = parts[1]
        rest = ".".join(parts[2:])
        block_map = {
            "norm1.weight": "input_layernorm.weight",
            "post_attn_norm.weight": "post_attention_layernorm.weight",
            "norm2.weight": "pre_feedforward_layernorm.weight",
            "post_mlp_norm.weight": "post_feedforward_layernorm.weight",
            "attn.q.weight": "self_attn.q_proj.weight",
            "attn.k.weight": "self_attn.k_proj.weight",
            "attn.v.weight": "self_attn.v_proj.weight",
            "attn.proj.weight": "self_attn.o_proj.weight",
            "attn.q_norm.weight": "self_attn.q_norm.weight",
            "attn.k_norm.weight": "self_attn.k_norm.weight",
            "mlp.gate.weight": "mlp.gate_proj.weight",
            "mlp.up.weight": "mlp.up_proj.weight",
            "mlp.down.weight": "mlp.down_proj.weight",
            "ple_block.input_gate.weight": "ple_block.per_layer_input_gate.weight",
            "ple_block.projection.weight": "ple_block.per_layer_projection.weight",
            "ple_block.post_norm.weight": "ple_block.post_per_layer_input_norm.weight",
            "layer_scalar": "layer_scalar",
        }
        if rest in block_map:
            return f"language_model.layers.{idx}.{block_map[rest]}"
    raise KeyError(f"Unmapped text leaf path: {meristax_path}")


def _vision_key_map(meristax_path: str) -> str:
    direct = {
        "patch_embed.weight": "vision_tower.patch_embedder.input_proj.weight",
        "pos_embed": "vision_tower.patch_embedder.position_embedding_table",
        "projector.proj.weight": "embed_vision.embedding_projection.weight",
    }
    if meristax_path in direct:
        return direct[meristax_path]
    if meristax_path.startswith("blocks."):
        parts = meristax_path.split(".")
        idx = parts[1]
        rest = ".".join(parts[2:])
        block_map = {
            "norm1.weight": "input_layernorm.weight",
            "post_attn_norm.weight": "post_attention_layernorm.weight",
            "norm2.weight": "pre_feedforward_layernorm.weight",
            "post_mlp_norm.weight": "post_feedforward_layernorm.weight",
            "attn.q.weight": "self_attn.q_proj.linear.weight",
            "attn.k.weight": "self_attn.k_proj.linear.weight",
            "attn.v.weight": "self_attn.v_proj.linear.weight",
            "attn.proj.weight": "self_attn.o_proj.linear.weight",
            "attn.q_norm.weight": "self_attn.q_norm.weight",
            "attn.k_norm.weight": "self_attn.k_norm.weight",
            "mlp.gate.weight": "mlp.gate_proj.linear.weight",
            "mlp.up.weight": "mlp.up_proj.linear.weight",
            "mlp.down.weight": "mlp.down_proj.linear.weight",
        }
        if rest in block_map:
            return f"vision_tower.encoder.layers.{idx}.{block_map[rest]}"
    raise KeyError(f"Unmapped vision leaf path: {meristax_path}")


def _audio_key_map(meristax_path: str) -> str:
    direct = {
        "stem.layer0.conv.weight": "audio_tower.subsample_conv_projection.layer0.conv.weight",
        "stem.layer0.norm.weight": "audio_tower.subsample_conv_projection.layer0.norm.weight",
        "stem.layer1.conv.weight": "audio_tower.subsample_conv_projection.layer1.conv.weight",
        "stem.layer1.norm.weight": "audio_tower.subsample_conv_projection.layer1.norm.weight",
        "stem.input_proj.weight": "audio_tower.subsample_conv_projection.input_proj_linear.weight",
        "output_proj.weight": "audio_tower.output_proj.weight",
        "output_proj.bias": "audio_tower.output_proj.bias",
        "projector.proj.weight": "embed_audio.embedding_projection.weight",
    }
    if meristax_path in direct:
        return direct[meristax_path]
    if meristax_path.startswith("blocks."):
        parts = meristax_path.split(".")
        idx = parts[1]
        rest = ".".join(parts[2:])
        prefix = f"audio_tower.layers.{idx}"
        fixed = {
            "pre_attn_norm.weight": f"{prefix}.norm_pre_attn.weight",
            "post_attn_norm.weight": f"{prefix}.norm_post_attn.weight",
            "out_norm.weight": f"{prefix}.norm_out.weight",
            "attn.relative_k_proj.weight": f"{prefix}.self_attn.relative_k_proj.weight",
            "attn.per_dim_scale": f"{prefix}.self_attn.per_dim_scale",
            "lconv.pre_norm.weight": f"{prefix}.lconv1d.pre_layer_norm.weight",
            "lconv.conv_norm.weight": f"{prefix}.lconv1d.conv_norm.weight",
            "lconv.depthwise_conv.weight": f"{prefix}.lconv1d.depthwise_conv1d.weight",
        }
        if rest in fixed:
            return fixed[rest]

        clip_prefixes = {
            "ffn1.fc1.": f"{prefix}.feed_forward1.ffw_layer_1.",
            "ffn1.fc2.": f"{prefix}.feed_forward1.ffw_layer_2.",
            "ffn2.fc1.": f"{prefix}.feed_forward2.ffw_layer_1.",
            "ffn2.fc2.": f"{prefix}.feed_forward2.ffw_layer_2.",
            "attn.q.": f"{prefix}.self_attn.q_proj.",
            "attn.k.": f"{prefix}.self_attn.k_proj.",
            "attn.v.": f"{prefix}.self_attn.v_proj.",
            "attn.proj.": f"{prefix}.self_attn.post.",
            "lconv.linear_start.": f"{prefix}.lconv1d.linear_start.",
            "lconv.linear_end.": f"{prefix}.lconv1d.linear_end.",
        }
        for src_p, dst_p in clip_prefixes.items():
            if rest.startswith(src_p):
                suffix = rest.removeprefix(src_p)
                if suffix in {
                    "linear.weight",
                    "input_min",
                    "input_max",
                    "output_min",
                    "output_max",
                }:
                    return f"{dst_p}{suffix}"

        ffn_norms = {
            "ffn1.pre_norm.weight": f"{prefix}.feed_forward1.pre_layer_norm.weight",
            "ffn1.post_norm.weight": f"{prefix}.feed_forward1.post_layer_norm.weight",
            "ffn2.pre_norm.weight": f"{prefix}.feed_forward2.pre_layer_norm.weight",
            "ffn2.post_norm.weight": f"{prefix}.feed_forward2.post_layer_norm.weight",
        }
        if rest in ffn_norms:
            return ffn_norms[rest]
    raise KeyError(f"Unmapped audio leaf path: {meristax_path}")


def _key_path_str(path: tuple[Any, ...]) -> str:
    parts: list[str] = []
    for key in path:
        if hasattr(key, "name"):
            parts.append(str(key.name))
        elif hasattr(key, "idx"):
            parts.append(str(key.idx))
        else:
            parts.append(str(key))
    return ".".join(parts)


def _fill_component[M: eqx.Module](
    template: M,
    state: Mapping[str, Any],
    mapper: Callable[[str], str],
    used: set[str],
    *,
    dtype: Any,
) -> M:
    def fill(path: tuple[Any, ...], leaf: Any) -> Any:
        if not isinstance(leaf, jax.ShapeDtypeStruct):
            return leaf
        dest = _key_path_str(path)
        upstream_name = mapper(dest)
        if upstream_name in used:
            raise ValueError(f"Duplicate upstream tensor mapping: {upstream_name!r}")
        if upstream_name not in state:
            raise KeyError(f"Missing upstream tensor {upstream_name!r} for {dest!r}")
        arr = to_numpy(state[upstream_name])
        if arr.shape != leaf.shape:
            raise ValueError(
                f"Shape mismatch for {upstream_name!r} -> {dest!r}: "
                f"{arr.shape} != {leaf.shape}"
            )
        used.add(upstream_name)
        return jnp.asarray(arr, dtype=dtype)

    return jax.tree_util.tree_map_with_path(fill, template)


def _load_upstream_state(weights_path: Path) -> dict[str, Any]:
    from safetensors import safe_open

    state: dict[str, Any] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        for key in f.keys():  # noqa: SIM118 - safetensors safe_open has .keys(), not __iter__
            state[key] = f.get_tensor(key)
    return state


def _convert_components(
    state: Mapping[str, Any], *, dtype: Any = jnp.bfloat16
) -> tuple[EmbeddingGemma2, EmbeddingGemma2VisionTower, EmbeddingGemma2AudioTower]:
    used: set[str] = set()
    key = jr.PRNGKey(0)
    text_tpl = eqx.filter_eval_shape(
        lambda: EmbeddingGemma2(
            text_config={}, vision_config=None, audio_config=None, key=key
        )
    )
    vision_tpl = eqx.filter_eval_shape(lambda: EmbeddingGemma2VisionTower(key=key))
    audio_tpl = eqx.filter_eval_shape(lambda: EmbeddingGemma2AudioTower(key=key))

    text_model = _fill_component(text_tpl, state, _text_key_map, used, dtype=dtype)
    vision_tower = _fill_component(
        vision_tpl, state, _vision_key_map, used, dtype=dtype
    )
    audio_tower = _fill_component(audio_tpl, state, _audio_key_map, used, dtype=dtype)

    unused = sorted(set(state) - used)
    if unused:
        raise ValueError(f"Unused upstream tensors ({len(unused)}): {unused[:10]}")
    if len(used) != 1376:
        raise ValueError(f"Expected 1376 mapped tensors, got {len(used)}.")
    return text_model, vision_tower, audio_tower


def _assemble_full(
    text_model: EmbeddingGemma2,
    vision_tower: EmbeddingGemma2VisionTower,
    audio_tower: EmbeddingGemma2AudioTower,
) -> EmbeddingGemma2:
    model = eqx.tree_at(
        lambda m: m.vision_tower,
        text_model,
        vision_tower,
        is_leaf=lambda x: x is None,
    )
    return eqx.tree_at(
        lambda m: m.audio_tower,
        model,
        audio_tower,
        is_leaf=lambda x: x is None,
    )


def _build_synthetic_inputs(
    tokenizer_path: Path,
) -> dict[str, EmbeddingGemma2Input]:
    # Generate reference token IDs independently of the Meristax runtime.
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path))

    # Deterministic synthetic RGB image (non-square to exercise NaFlex).
    y = np.linspace(0, 255, 96, dtype=np.uint8)[:, None]
    x = np.linspace(0, 255, 144, dtype=np.uint8)[None, :]
    img = np.stack(
        (
            np.broadcast_to(y, (96, 144)),
            np.broadcast_to(x, (96, 144)),
            ((y.astype(np.uint16) + x.astype(np.uint16)) // 2).astype(np.uint8),
        ),
        axis=-1,
    )

    # Deterministic 1.0 s 16 kHz dual-tone waveform.
    t = np.arange(16000, dtype=np.float32) / 16000.0
    wave = (
        0.35 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(2.0 * np.pi * 880.0 * t)
    ).astype(np.float32)

    # Deterministic 2-frame video + 2-second soundtrack.
    t2 = np.arange(32000, dtype=np.float32) / 16000.0
    wave2 = (0.3 * np.sin(2.0 * np.pi * 330.0 * t2)).astype(np.float32)
    vid_frames = [img, np.flip(img, axis=1).copy()]
    vid = preprocess_video(
        vid_frames,
        timestamps_s=[0.0, 1.0],
        audio=wave2,
        max_soft_tokens=70,
        add_timestamps=True,
    )

    return {
        "text_query": prepare_input(
            text="How does JAX handle automatic differentiation?",
            task="Retrieval",
            tokenizer=tok,
        ),
        "text_document": prepare_input(
            text="JAX transforms NumPy-like Python functions with grad, jit, and vmap.",
            title="JAX Overview",
            tokenizer=tok,
        ),
        "image": prepare_input(
            text="<|image|> synthetic color gradient",
            images=img,
            image_max_soft_tokens=70,
            tokenizer=tok,
        ),
        "audio": prepare_input(
            text="<|audio|> synthetic dual-tone audio",
            audio=wave,
            tokenizer=tok,
        ),
        "video": prepare_input(
            text="<|video|> synthetic two-frame video",
            video=vid,
            tokenizer=tok,
        ),
    }


def _torch_pool_and_normalize(
    last_hidden_state: Any, attention_mask: Any, *, truncate_dim: int | None = None
) -> np.ndarray:
    import torch

    mask = attention_mask.to(torch.float32).unsqueeze(-1)
    pooled = (last_hidden_state.to(torch.float32) * mask).sum(dim=1) / mask.sum(
        dim=1
    ).clamp(min=1.0)
    if truncate_dim is not None:
        pooled = pooled[:, :truncate_dim]
    normed = torch.nn.functional.normalize(pooled, p=2, dim=-1)
    return normed.squeeze(0).to(last_hidden_state.dtype).to(torch.float32).cpu().numpy()


def _run_upstream_torch(
    repo_dir: str,
    cases: Mapping[str, EmbeddingGemma2Input],
    *,
    torch_dtype: Any,
) -> dict[str, np.ndarray]:
    import torch
    from transformers import EmbeddingGemma2Model

    model = EmbeddingGemma2Model.from_pretrained(
        repo_dir,
        revision=UPSTREAM_REVISION,
        dtype=torch_dtype,
        attn_implementation="eager",
    )
    model.eval()
    outputs: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, inp in cases.items():
            kwargs: dict[str, Any] = {
                "input_ids": torch.tensor(np.asarray(inp.input_ids), dtype=torch.long)[
                    None
                ],
                "attention_mask": torch.tensor(
                    np.asarray(inp.attention_mask), dtype=torch.long
                )[None],
            }
            if inp.pixel_values is not None:
                pv = np.asarray(inp.pixel_values)
                pv_f = (
                    pv.astype(np.float32) * (1.0 / 255.0)
                    if pv.dtype == np.uint8
                    else pv.astype(np.float32)
                )
                kwargs["pixel_values"] = torch.tensor(pv_f, dtype=torch_dtype)
                kwargs["image_position_ids"] = torch.tensor(
                    np.asarray(inp.image_position_ids), dtype=torch.long
                )
            if inp.video_pixel_values is not None:
                vpv = np.asarray(inp.video_pixel_values)
                vpv_f = (
                    vpv.astype(np.float32) * (1.0 / 255.0)
                    if vpv.dtype == np.uint8
                    else vpv.astype(np.float32)
                )
                kwargs["pixel_values_videos"] = torch.tensor(vpv_f, dtype=torch_dtype)
                kwargs["video_position_ids"] = torch.tensor(
                    np.asarray(inp.video_position_ids), dtype=torch.long
                )
                kwargs["num_frames_per_video"] = torch.tensor(
                    [vpv.shape[0]], dtype=torch.long
                )
            if inp.audio_features is not None:
                kwargs["input_features"] = torch.tensor(
                    np.asarray(inp.audio_features, dtype=np.float32), dtype=torch_dtype
                )
                kwargs["input_features_mask"] = torch.tensor(
                    np.asarray(inp.audio_mask), dtype=torch.bool
                )

            out = model(**kwargs).last_hidden_state
            outputs[name] = _torch_pool_and_normalize(out, kwargs["attention_mask"])
            if name == "text_query":
                for dim in (128, 256, 512):
                    outputs[f"{name}_mrl{dim}"] = _torch_pool_and_normalize(
                        out, kwargs["attention_mask"], truncate_dim=dim
                    )
    del model
    return outputs


def _to_jax_input(inp: EmbeddingGemma2Input) -> EmbeddingGemma2Input:
    return EmbeddingGemma2Input(
        input_ids=jnp.asarray(inp.input_ids, dtype=jnp.int32),
        attention_mask=jnp.asarray(inp.attention_mask, dtype=jnp.bool_),
        pixel_values=(
            None if inp.pixel_values is None else jnp.asarray(inp.pixel_values)
        ),
        image_position_ids=(
            None
            if inp.image_position_ids is None
            else jnp.asarray(inp.image_position_ids, dtype=jnp.int32)
        ),
        video_pixel_values=(
            None
            if inp.video_pixel_values is None
            else jnp.asarray(inp.video_pixel_values)
        ),
        video_position_ids=(
            None
            if inp.video_position_ids is None
            else jnp.asarray(inp.video_position_ids, dtype=jnp.int32)
        ),
        audio_features=(
            None if inp.audio_features is None else jnp.asarray(inp.audio_features)
        ),
        audio_mask=(
            None
            if inp.audio_mask is None
            else jnp.asarray(inp.audio_mask, dtype=jnp.bool_)
        ),
    )


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))


def _verify_parity(
    full_f32: EmbeddingGemma2,
    full_bf16: EmbeddingGemma2,
    text_only_bf16: EmbeddingGemma2,
    cases: Mapping[str, EmbeddingGemma2Input],
    upstream_f32: Mapping[str, np.ndarray],
    upstream_bf16: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    @eqx.filter_jit
    def _eval(
        model: EmbeddingGemma2,
        inp: EmbeddingGemma2Input,
        truncate_dim: int | None = None,
    ) -> jax.Array:
        return model(inp, truncate_dim=truncate_dim, inference=True)

    metrics: dict[str, Any] = {"float32": {}, "bfloat16": {}}
    for name, inp in cases.items():
        j_inp = _to_jax_input(inp)
        f32_out = np.asarray(_eval(full_f32, j_inp), dtype=np.float32)
        metrics["float32"][name] = FLOAT32_TOLERANCE.check(
            f32_out, upstream_f32[name], label=f"f32/{name}"
        )

        bf16_raw = _eval(full_bf16, j_inp)
        bf16_out = np.asarray(bf16_raw.astype(jnp.float32), dtype=np.float32)
        err = BFLOAT16_TOLERANCE.check(
            bf16_out, upstream_bf16[name], label=f"bf16/{name}"
        )
        cos = _cosine(bf16_out, upstream_bf16[name])
        print(f"bf16/{name}: cosine={cos:.6f}", flush=True)
        if cos < BFLOAT16_MIN_COSINE:
            raise ValueError(
                f"bf16/{name}: cosine similarity {cos:.6f} < {BFLOAT16_MIN_COSINE}"
            )
        metrics["bfloat16"][name] = {**err, "cosine": cos}

        if name == "text_query":
            for dim in (128, 256, 512):
                f32_mrl = np.asarray(_eval(full_f32, j_inp, dim), dtype=np.float32)
                FLOAT32_TOLERANCE.check(
                    f32_mrl,
                    upstream_f32[f"{name}_mrl{dim}"],
                    label=f"f32/{name}_mrl{dim}",
                )
                bf16_mrl = np.asarray(
                    _eval(full_bf16, j_inp, dim).astype(jnp.float32),
                    dtype=np.float32,
                )
                BFLOAT16_TOLERANCE.check(
                    bf16_mrl,
                    upstream_bf16[f"{name}_mrl{dim}"],
                    label=f"bf16/{name}_mrl{dim}",
                )
                mrl_cos = _cosine(bf16_mrl, upstream_bf16[f"{name}_mrl{dim}"])
                if mrl_cos < BFLOAT16_MIN_COSINE:
                    raise ValueError(
                        f"bf16/{name}_mrl{dim}: cosine similarity {mrl_cos:.6f} < {BFLOAT16_MIN_COSINE}"
                    )
            # Selective text-only model must match full model bit-for-bit on text.
            subset_out = to_numpy(_eval(text_only_bf16, j_inp))
            full_raw = to_numpy(bf16_raw)
            if not np.array_equal(subset_out, full_raw):
                raise ValueError(
                    "Selectively loaded text-only model differed from full model on text input."
                )
    return metrics


def _write_reference_npz(
    output_path: Path,
    cases: Mapping[str, EmbeddingGemma2Input],
    upstream_f32: Mapping[str, np.ndarray],
    upstream_bf16: Mapping[str, np.ndarray],
) -> None:
    payload: dict[str, np.ndarray] = {}
    for name, inp in cases.items():
        payload[f"input_{name}_ids"] = np.asarray(inp.input_ids, dtype=np.int32)
        payload[f"input_{name}_mask"] = np.asarray(inp.attention_mask, dtype=bool)
        if inp.pixel_values is not None:
            payload[f"input_{name}_pixel_values"] = np.asarray(inp.pixel_values)
            payload[f"input_{name}_image_position_ids"] = np.asarray(
                inp.image_position_ids, dtype=np.int32
            )
        if inp.video_pixel_values is not None:
            payload[f"input_{name}_video_pixel_values"] = np.asarray(
                inp.video_pixel_values
            )
            payload[f"input_{name}_video_position_ids"] = np.asarray(
                inp.video_position_ids, dtype=np.int32
            )
        if inp.audio_features is not None:
            payload[f"input_{name}_audio_features"] = np.asarray(
                inp.audio_features, dtype=np.float32
            )
            payload[f"input_{name}_audio_mask"] = np.asarray(inp.audio_mask, dtype=bool)

    for key, value in upstream_f32.items():
        payload[f"f32_{key}"] = np.asarray(value, dtype=np.float32)
    for key, value in upstream_bf16.items():
        # Widen bfloat16 outputs losslessly to standard float32 for allow_pickle=False .npz.
        payload[f"bf16_{key}"] = np.asarray(value, dtype=np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    print(f"Wrote parity reference fixture to {output_path}", flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_arguments(parser)
    parser.add_argument(
        "--references-only",
        action="store_true",
        help="Only generate the parity reference .npz fixture without staging checkpoints.",
    )
    parser.add_argument(
        "--references-out",
        type=resolved_path,
        default=None,
        help="Optional path to write embeddinggemma2_reference.npz.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    to_convert: list[str] = []
    if not args.references_only:
        to_convert = pending_variants(parser, args, VARIANTS)
        if not to_convert and args.references_out is None:
            return

    import torch
    from huggingface_hub import hf_hub_download

    weights_path = Path(
        hf_hub_download(
            UPSTREAM_REPO, UPSTREAM_WEIGHTS_FILE, revision=UPSTREAM_REVISION
        )
    )
    tokenizer_path = Path(
        hf_hub_download(
            UPSTREAM_REPO, UPSTREAM_TOKENIZER_FILE, revision=UPSTREAM_REVISION
        )
    )
    weights_sha = verify_upstream(weights_path, UPSTREAM_WEIGHTS_SHA256)
    tokenizer_sha = verify_upstream(tokenizer_path, UPSTREAM_TOKENIZER_SHA256)

    cases = _build_synthetic_inputs(tokenizer_path)
    print("Running upstream transformers EmbeddingGemma2Model (float32)...", flush=True)
    upstream_f32 = _run_upstream_torch(UPSTREAM_REPO, cases, torch_dtype=torch.float32)
    print(
        "Running upstream transformers EmbeddingGemma2Model (bfloat16)...", flush=True
    )
    upstream_bf16 = _run_upstream_torch(
        UPSTREAM_REPO, cases, torch_dtype=torch.bfloat16
    )

    if args.references_out is not None or args.references_only:
        ref_path = args.references_out or (
            ROOT / "tests" / "data" / "embeddinggemma2_reference.npz"
        )
        _write_reference_npz(ref_path, cases, upstream_f32, upstream_bf16)
        if args.references_only:
            return

    state = _load_upstream_state(weights_path)
    text_f32, vision_f32, audio_f32 = _convert_components(state, dtype=jnp.float32)
    full_f32 = _assemble_full(text_f32, vision_f32, audio_f32)

    text_bf16, vision_bf16, audio_bf16 = _convert_components(state, dtype=jnp.bfloat16)
    full_bf16 = _assemble_full(text_bf16, vision_bf16, audio_bf16)

    metrics = _verify_parity(
        full_f32, full_bf16, text_bf16, cases, upstream_f32, upstream_bf16
    )
    del full_f32, text_f32, vision_f32, audio_f32, full_bf16, state

    provenance = {
        "upstream_repo": UPSTREAM_REPO,
        "upstream_revision": UPSTREAM_REVISION,
        "upstream_weights_sha256": weights_sha,
        "upstream_tokenizer_sha256": tokenizer_sha,
        "parity": metrics,
    }

    text_probe_in = _to_jax_input(cases["text_query"])
    vision_probe_in = (
        jnp.asarray(cases["image"].pixel_values[0]),
        jnp.asarray(cases["image"].image_position_ids[0], dtype=jnp.int32),
    )
    audio_probe_in = (
        jnp.asarray(cases["audio"].audio_features[0]),
        jnp.asarray(cases["audio"].audio_mask[0], dtype=jnp.bool_),
    )

    if "embeddinggemma2_text" in to_convert:
        text_out = text_bf16(text_probe_in, inference=True)
        save_converted(
            args.output_dir,
            "embeddinggemma2_text",
            text_bf16,
            text_bf16.model_config,
            provenance=provenance,
            probe=lambda m: m(text_probe_in, inference=True),
            outputs=text_out,
            companion_files={"tokenizer.json": tokenizer_path},
            input_spec=EmbeddingGemma2PreprocessingSpec().to_dict(),
        )
    if "embeddinggemma2_vision_tower" in to_convert:
        vision_out = vision_bf16(*vision_probe_in, inference=True)
        save_converted(
            args.output_dir,
            "embeddinggemma2_vision_tower",
            vision_bf16,
            vision_bf16.model_config,
            provenance=provenance,
            probe=lambda m: m(*vision_probe_in, inference=True),
            outputs=vision_out,
        )
    if "embeddinggemma2_audio_tower" in to_convert:
        audio_out = audio_bf16(*audio_probe_in, inference=True)
        save_converted(
            args.output_dir,
            "embeddinggemma2_audio_tower",
            audio_bf16,
            audio_bf16.model_config,
            provenance=provenance,
            probe=lambda m: m(*audio_probe_in, inference=True),
            outputs=audio_out,
        )


if __name__ == "__main__":
    main()
