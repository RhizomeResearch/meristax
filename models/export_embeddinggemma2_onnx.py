"""Export EmbeddingGemma 2 into modular opset-18 float32 ONNX graphs via jax2onnx."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    # Import siblings as ``models.*`` from the root, not ``models/`` itself,
    # where ``models/ast.py`` would shadow the standard library's ``ast``.
    sys.path[0] = str(ROOT)

import argparse
import math
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from meristax.core._quantize import (
    has_quantized_nodes,
    has_unwrapped_quantized_nodes,
    is_resolution_wrapper,
)
from meristax.multimodal.models.embeddinggemma2.audio import EmbeddingGemma2AudioTower
from meristax.multimodal.models.embeddinggemma2.model import (
    EmbeddingGemma2,
    _normalize_modalities,
    embeddinggemma2,
)
from meristax.multimodal.models.embeddinggemma2.vision import EmbeddingGemma2VisionTower
from meristax.multimodal.preprocessing import EmbeddingGemma2PreprocessingSpec
from meristax.serialization import from_pretrained

_PROTOBUF_EXTERNAL_DATA_THRESHOLD = (2 * 1024**3) - (64 * 1024**2)
_DEFAULT_SPEC = EmbeddingGemma2PreprocessingSpec()
_ONNX_OPSET = 18


def _has_resolution_wrapper(tree: Any) -> bool:
    found = False

    def inspect(node: Any) -> Any:
        nonlocal found
        if is_resolution_wrapper(node):
            found = True
        return node

    jax.tree.map(inspect, tree, is_leaf=is_resolution_wrapper)
    return found


def _has_cudnn_attention(model: eqx.Module) -> bool:
    found = False

    def is_attn_node(node: Any) -> bool:
        return isinstance(node, eqx.Module) and hasattr(node, "implementation")

    def inspect(node: Any) -> Any:
        nonlocal found
        if is_attn_node(node) and getattr(node, "implementation", None) == "cudnn":
            found = True
        return node

    jax.tree.map(inspect, model, is_leaf=is_attn_node)
    return found


def validate_exportable_model(model: EmbeddingGemma2) -> None:
    """Reject cuDNN attention, quantized leaves, and non-float32 weights before tracing."""
    if _has_cudnn_attention(model):
        raise ValueError(
            "EmbeddingGemma 2 ONNX export requires implementation='xla'; "
            "switch cuDNN attention modules back via "
            "`with_attention_implementation(model, 'xla')` before exporting."
        )
    if (
        has_quantized_nodes(model)
        or has_unwrapped_quantized_nodes(model)
        or _has_resolution_wrapper(model)
    ):
        raise ValueError(
            "Quantized or quantization-wrapped leaves cannot be exported to "
            "float32 opset-18 ONNX graphs; export a float32 model instead."
        )
    bad_dtypes = sorted(
        {
            str(leaf.dtype)
            for leaf in jax.tree.leaves(model)
            if eqx.is_inexact_array(leaf) and leaf.dtype != jnp.float32
        }
    )
    if bad_dtypes:
        raise ValueError(
            "EmbeddingGemma 2 opset-18 ONNX export requires float32 parameters "
            f"(found {', '.join(bad_dtypes)}); load or cast the model with "
            "dtype=jnp.float32 before exporting."
        )


def _load_model_for_export(
    source: str,
    *,
    revision: str | None,
    modalities: tuple[str, ...],
) -> EmbeddingGemma2:
    local = Path(source).expanduser()
    if local.is_dir():
        if (local / "config.json").is_file():
            loaded = from_pretrained(local, dtype=jnp.float32, inference_mode=True)
            if not isinstance(loaded, EmbeddingGemma2):
                raise TypeError(
                    f"Expected an EmbeddingGemma2 checkpoint at {local}, got {type(loaded).__name__}."
                )
            missing = [m for m in modalities if m not in loaded.modalities]
            if missing:
                raise ValueError(
                    f"Checkpoint at {local} has modalities={loaded.modalities}, "
                    f"missing requested {tuple(missing)}."
                )
            return loaded

        # Support either Hub subfolder layout (text/, vision/, audio/) or staged
        # conversion layout (embeddinggemma2_text/, embeddinggemma2_vision_tower/, ...).
        candidates = {
            "text": ("text", "embeddinggemma2_text"),
            "vision": ("vision", "embeddinggemma2_vision_tower"),
            "audio": ("audio", "embeddinggemma2_audio_tower"),
        }

        def resolve_sub(mod: str) -> Path:
            for name in candidates[mod]:
                sub = local / name
                if (sub / "config.json").is_file():
                    return sub
            raise FileNotFoundError(
                f"Could not find {mod!r} component checkpoint under {local} "
                f"(checked {candidates[mod]})."
            )

        def load_component(mod: str) -> Any:
            return from_pretrained(
                resolve_sub(mod), dtype=jnp.float32, inference_mode=True
            )
    elif source == "RhizomeResearch/embeddinggemma-2":
        return embeddinggemma2(
            pretrained=True,
            modalities=modalities,
            dtype=jnp.float32,
            inference_mode=True,
            revision=revision,
        )
    else:

        def load_component(mod: str) -> Any:
            return from_pretrained(
                source,
                subfolder=mod,
                revision=revision,
                dtype=jnp.float32,
                inference_mode=True,
            )

    return _assemble_component_model(load_component, modalities=modalities)


def _assemble_component_model(
    load_component: Callable[[str], Any],
    *,
    modalities: tuple[str, ...],
) -> EmbeddingGemma2:
    loaded_text = load_component("text")
    if not isinstance(loaded_text, EmbeddingGemma2):
        raise TypeError(
            f"Expected 'text' component to be EmbeddingGemma2, got {type(loaded_text).__name__}."
        )
    model = loaded_text
    if "vision" in modalities:
        vision = load_component("vision")
        if not isinstance(vision, EmbeddingGemma2VisionTower):
            raise TypeError(
                "Expected 'vision' component to be EmbeddingGemma2VisionTower, "
                f"got {type(vision).__name__}."
            )
        model = eqx.tree_at(
            lambda m: m.vision_tower,
            model,
            vision,
            is_leaf=lambda x: x is None,
        )
    if "audio" in modalities:
        audio = load_component("audio")
        if not isinstance(audio, EmbeddingGemma2AudioTower):
            raise TypeError(
                "Expected 'audio' component to be EmbeddingGemma2AudioTower, "
                f"got {type(audio).__name__}."
            )
        model = eqx.tree_at(
            lambda m: m.audio_tower,
            model,
            audio,
            is_leaf=lambda x: x is None,
        )
    return model


def _save_onnx_proto(model_proto: Any, output_path: Path) -> None:
    import onnx

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if model_proto.ByteSize() >= _PROTOBUF_EXTERNAL_DATA_THRESHOLD:
        data_name = f"{output_path.name}.data"
        onnx.save_model(
            model_proto,
            str(output_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=data_name,
        )
    else:
        onnx.save_model(model_proto, str(output_path))
    onnx.checker.check_model(str(output_path))


def _export_graph(
    fn: Any,
    *,
    specs: list[Any],
    input_names: list[str],
    output_names: list[str],
    model_name: str,
    output_path: Path,
    dynamic_batch: bool,
    verify_ort: bool,
    sample_inputs: tuple[np.ndarray, ...],
) -> None:
    import jax2onnx

    try:
        proto = jax2onnx.to_onnx(
            fn,
            inputs=specs,
            opset=_ONNX_OPSET,
            model_name=model_name,
            input_names=input_names,
            output_names=output_names,
        )
    except Exception as exc:
        if dynamic_batch:
            raise RuntimeError(
                f"Dynamic batch ('B') ONNX export failed for {model_name}. "
                "Upstream jax2onnx cannot symbolically lower some shape ops "
                "under a symbolic batch dimension; pass an explicit integer "
                "--batch-size (for example --batch-size 1) instead."
            ) from exc
        raise

    _save_onnx_proto(proto, output_path)
    print(f"Exported {output_path} ({output_path.stat().st_size} bytes)", flush=True)

    if verify_ort:
        import onnxruntime as ort

        sess = ort.InferenceSession(
            str(output_path), providers=["CPUExecutionProvider"]
        )
        jax_out = np.asarray(jax.jit(fn)(*tuple(jnp.asarray(a) for a in sample_inputs)))
        ort_inputs = {
            name: arr for name, arr in zip(input_names, sample_inputs, strict=True)
        }
        (ort_out,) = sess.run(output_names, ort_inputs)
        max_diff = float(np.max(np.abs(jax_out - ort_out)))
        print(
            f"Verified {output_path.name} on ORT CPU: max_abs_diff={max_diff:.3e}",
            flush=True,
        )
        if not np.allclose(ort_out, jax_out, atol=1e-4, rtol=0.0):
            raise AssertionError(
                f"ORT parity failed for {output_path.name}: max_abs_diff={max_diff:.3e} > 1e-4."
            )


def export_embeddinggemma2_onnx(
    model: EmbeddingGemma2,
    *,
    output_dir: Path,
    modalities: tuple[str, ...],
    batch_size: int | str = 1,
    text_len: int = 512,
    vision_budget: int = 280,
    audio_frames: int = 512,
    truncate_dim: int | None = None,
    verify_ort: bool = False,
) -> list[Path]:
    """Export requested EmbeddingGemma 2 modules to opset-18 float32 ONNX files."""
    modalities = _normalize_modalities(modalities)
    validate_exportable_model(model)
    model = eqx.nn.inference_mode(model)

    if batch_size == "dynamic":
        dynamic_batch = True
        batch_axis: int | str = "B"
        concrete_batch = 2
    elif (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError(
            f"batch_size must be a positive integer or 'dynamic', got {batch_size!r}."
        )
    else:
        dynamic_batch = False
        batch_axis = batch_size
        concrete_batch = batch_size

    if isinstance(text_len, bool) or not isinstance(text_len, int) or text_len <= 0:
        raise ValueError(f"text_len must be a positive integer, got {text_len!r}.")
    if (
        isinstance(audio_frames, bool)
        or not isinstance(audio_frames, int)
        or audio_frames <= 0
    ):
        raise ValueError(
            f"audio_frames must be a positive integer, got {audio_frames!r}."
        )
    if (
        isinstance(vision_budget, bool)
        or vision_budget not in _DEFAULT_SPEC.supported_soft_tokens
    ):
        raise ValueError(
            f"vision_budget must be one of {_DEFAULT_SPEC.supported_soft_tokens}, "
            f"got {vision_budget!r}."
        )
    if truncate_dim is not None and (
        isinstance(truncate_dim, bool) or truncate_dim not in model.text_model.mrl_dims
    ):
        raise ValueError(
            f"truncate_dim must be one of {model.text_model.mrl_dims}, got {truncate_dim!r}."
        )

    rng = np.random.default_rng(0)
    written: list[Path] = []
    text_dim = model.text_model.dim

    if "vision" in modalities:
        if model.vision_tower is None:
            raise ValueError(
                "Requested 'vision' ONNX export, but model.vision_tower is None."
            )
        k = model.vision_tower.pooling_kernel_size
        n_patches = vision_budget * (k * k)
        patch_dim = 3 * model.vision_tower.patch_size * model.vision_tower.patch_size

        def vision_fn(
            pixel_values: jax.Array, pixel_position_ids: jax.Array
        ) -> jax.Array:
            return jax.vmap(
                lambda pv, pos: model.encode_vision(pv, pos, inference=True)
            )(pixel_values, pixel_position_ids)

        pv_sample = rng.random((concrete_batch, n_patches, patch_dim), dtype=np.float32)
        max_soft_side = model.vision_tower.position_embedding_size // k
        if max_soft_side < 1:
            raise ValueError(
                f"vision_tower.position_embedding_size "
                f"({model.vision_tower.position_embedding_size}) must be at least "
                f"pooling_kernel_size ({k})."
            )
        # Build a balanced 2D soft-token grid within position_embedding_size, leaving
        # at least one tail-padded soft token when vision_budget >= 2 so ORT checks
        # masked 3x3 pooling.
        target_soft = min(
            vision_budget - 1 if vision_budget >= 2 else vision_budget,
            max_soft_side * max_soft_side,
        )
        soft_h = min(max_soft_side, max(1, math.isqrt(target_soft)))
        soft_w = min(max_soft_side, target_soft // soft_h)
        grid_w = soft_w * k
        grid_h = soft_h * k
        valid_patches = grid_w * grid_h
        pos_one = np.full((n_patches, 2), -1, dtype=np.int32)
        pos_one[:valid_patches] = np.stack(
            np.meshgrid(
                np.arange(grid_w, dtype=np.int32),
                np.arange(grid_h, dtype=np.int32),
                indexing="xy",
            ),
            axis=-1,
        ).reshape(valid_patches, 2)
        pos_sample = np.broadcast_to(
            pos_one[None], (concrete_batch, n_patches, 2)
        ).copy()
        vision_path = output_dir / "vision_encoder.onnx"
        _export_graph(
            vision_fn,
            specs=[
                jax.ShapeDtypeStruct((batch_axis, n_patches, patch_dim), jnp.float32),
                jax.ShapeDtypeStruct((batch_axis, n_patches, 2), jnp.int32),
            ],
            input_names=["pixel_values", "pixel_position_ids"],
            output_names=["vision_embeds"],
            model_name="embeddinggemma2_vision_encoder",
            output_path=vision_path,
            dynamic_batch=dynamic_batch,
            verify_ort=verify_ort,
            sample_inputs=(pv_sample, pos_sample),
        )
        written.append(vision_path)

    if "audio" in modalities:
        if model.audio_tower is None:
            raise ValueError(
                "Requested 'audio' ONNX export, but model.audio_tower is None."
            )
        mel_bins = model.audio_tower.num_mel_bins

        def audio_fn(audio_features: jax.Array, audio_mask: jax.Array) -> jax.Array:
            return jax.vmap(
                lambda feat, m: model.encode_audio(feat, m, inference=True)
            )(audio_features, audio_mask)

        feat_sample = rng.standard_normal(
            (concrete_batch, audio_frames, mel_bins)
        ).astype(np.float32)
        mask_sample = np.ones((concrete_batch, audio_frames), dtype=bool)
        if audio_frames >= 8:
            # Tail-pad 4 STFT frames so ORT verification exercises masked Conformer attention.
            mask_sample[:, -4:] = False
        audio_path = output_dir / "audio_encoder.onnx"
        _export_graph(
            audio_fn,
            specs=[
                jax.ShapeDtypeStruct((batch_axis, audio_frames, mel_bins), jnp.float32),
                jax.ShapeDtypeStruct((batch_axis, audio_frames), jnp.bool_),
            ],
            input_names=["audio_features", "audio_mask"],
            output_names=["audio_embeds"],
            model_name="embeddinggemma2_audio_encoder",
            output_path=audio_path,
            dynamic_batch=dynamic_batch,
            verify_ort=verify_ort,
            sample_inputs=(feat_sample, mask_sample),
        )
        written.append(audio_path)

    max_text_id = min(
        1000,
        model.text_model.vocab_size,
        model.image_token_id,
        model.audio_token_id,
        model.video_token_id,
    )
    if max_text_id > 0:
        low_text_id = 3 if max_text_id > 3 else 0
        ids_sample = rng.integers(
            low_text_id,
            max_text_id,
            size=(concrete_batch, text_len),
            dtype=np.int32,
        )
    else:
        placeholders = {
            model.image_token_id,
            model.audio_token_id,
            model.video_token_id,
        }
        upper_vocab = min(1000, model.text_model.vocab_size)
        valid_ids = [
            tid
            for tid in range(3 if upper_vocab > 3 else 0, upper_vocab)
            if tid not in placeholders
        ] or [tid for tid in range(upper_vocab) if tid not in placeholders]
        if not valid_ids:
            raise ValueError(
                "Cannot sample non-placeholder text token IDs from vocabulary of "
                f"size {model.text_model.vocab_size}."
            )
        ids_sample = rng.choice(
            np.asarray(valid_ids, dtype=np.int32),
            size=(concrete_batch, text_len),
        )
    attn_sample = np.ones((concrete_batch, text_len), dtype=bool)
    if text_len > 1:
        attn_sample[:, -1] = False

    if modalities == ("text",):

        def text_fn(input_ids: jax.Array, attention_mask: jax.Array) -> jax.Array:
            return jax.vmap(
                lambda ids, m: model.encode_text(
                    ids, m, truncate_dim=truncate_dim, inference=True
                )
            )(input_ids, attention_mask)

        text_path = output_dir / "text_model.onnx"
        _export_graph(
            text_fn,
            specs=[
                jax.ShapeDtypeStruct((batch_axis, text_len), jnp.int32),
                jax.ShapeDtypeStruct((batch_axis, text_len), jnp.bool_),
            ],
            input_names=["input_ids", "attention_mask"],
            output_names=["embeddings"],
            model_name="embeddinggemma2_text_model",
            output_path=text_path,
            dynamic_batch=dynamic_batch,
            verify_ort=verify_ort,
            sample_inputs=(ids_sample, attn_sample),
        )
        written.append(text_path)
    else:
        has_vision = "vision" in modalities
        has_audio = "audio" in modalities
        audio_out_len = ((audio_frames + 1) // 2 + 1) // 2

        fusion_ids = ids_sample.copy()
        fusion_attn = attn_sample.copy()
        # Inject real multimodal placeholder tokens and non-trivial masks so
        # --verify-ort exercises both _compact_soft_tokens and _splice_soft_tokens.
        usable_slots = max(text_len - 2, 0)
        slot_cursor = 1 if text_len > 2 else 0
        n_streams = (2 if has_vision else 0) + (1 if has_audio else 0)
        per_stream = usable_slots // max(n_streams, 1)

        def _make_sparse_mask(length: int, active_count: int) -> np.ndarray:
            mask = np.zeros((concrete_batch, length), dtype=bool)
            if active_count <= 0:
                return mask
            if length > active_count:
                # Leave index 0 False so compaction must shift valid tokens forward.
                mask[:, 1 : 1 + active_count] = True
            else:
                mask[:, :active_count] = True
            return mask

        specs: list[Any] = [
            jax.ShapeDtypeStruct((batch_axis, text_len), jnp.int32),
            jax.ShapeDtypeStruct((batch_axis, text_len), jnp.bool_),
        ]
        input_names = ["input_ids", "attention_mask"]
        samples: list[np.ndarray] = [fusion_ids, fusion_attn]

        if has_vision:
            n_img = min(vision_budget, per_stream)
            n_vid = min(vision_budget, per_stream)
            if n_img > 0:
                fusion_ids[:, slot_cursor : slot_cursor + n_img] = model.image_token_id
                slot_cursor += n_img
            if n_vid > 0:
                fusion_ids[:, slot_cursor : slot_cursor + n_vid] = model.video_token_id
                slot_cursor += n_vid
            specs.extend(
                [
                    jax.ShapeDtypeStruct(
                        (batch_axis, vision_budget, text_dim), jnp.float32
                    ),
                    jax.ShapeDtypeStruct((batch_axis, vision_budget), jnp.bool_),
                    jax.ShapeDtypeStruct(
                        (batch_axis, vision_budget, text_dim), jnp.float32
                    ),
                    jax.ShapeDtypeStruct((batch_axis, vision_budget), jnp.bool_),
                ]
            )
            input_names.extend(
                ["vision_embeds", "vision_mask", "video_embeds", "video_mask"]
            )
            samples.extend(
                [
                    rng.standard_normal(
                        (concrete_batch, vision_budget, text_dim)
                    ).astype(np.float32),
                    _make_sparse_mask(vision_budget, n_img),
                    rng.standard_normal(
                        (concrete_batch, vision_budget, text_dim)
                    ).astype(np.float32),
                    _make_sparse_mask(vision_budget, n_vid),
                ]
            )
        if has_audio:
            n_aud = min(audio_out_len, per_stream)
            if n_aud > 0:
                fusion_ids[:, slot_cursor : slot_cursor + n_aud] = model.audio_token_id
                slot_cursor += n_aud
            specs.extend(
                [
                    jax.ShapeDtypeStruct(
                        (batch_axis, audio_out_len, text_dim), jnp.float32
                    ),
                    jax.ShapeDtypeStruct((batch_axis, audio_out_len), jnp.bool_),
                ]
            )
            input_names.extend(["audio_embeds", "audio_mask"])
            samples.extend(
                [
                    rng.standard_normal(
                        (concrete_batch, audio_out_len, text_dim)
                    ).astype(np.float32),
                    _make_sparse_mask(audio_out_len, n_aud),
                ]
            )

        def fusion_fn(*args: jax.Array) -> jax.Array:
            input_ids, attention_mask = args[0], args[1]
            cursor = 2
            v_emb = v_mask = vid_emb = vid_mask = a_emb = a_mask = None
            if has_vision:
                v_emb, v_mask, vid_emb, vid_mask = args[cursor : cursor + 4]
                cursor += 4
            if has_audio:
                a_emb, a_mask = args[cursor : cursor + 2]

            def one(
                ids: jax.Array,
                mask: jax.Array,
                ve: jax.Array | None,
                vm: jax.Array | None,
                vide: jax.Array | None,
                vidm: jax.Array | None,
                ae: jax.Array | None,
                am: jax.Array | None,
            ) -> jax.Array:
                return model.encode_with_embeds(
                    ids,
                    mask,
                    vision_embeds=ve,
                    video_embeds=vide,
                    audio_embeds=ae,
                    vision_mask=vm,
                    video_mask=vidm,
                    audio_mask=am,
                    truncate_dim=truncate_dim,
                    inference=True,
                )

            return jax.vmap(one)(
                input_ids,
                attention_mask,
                v_emb,
                v_mask,
                vid_emb,
                vid_mask,
                a_emb,
                a_mask,
            )

        fusion_path = output_dir / "text_fusion.onnx"
        _export_graph(
            fusion_fn,
            specs=specs,
            input_names=input_names,
            output_names=["embeddings"],
            model_name="embeddinggemma2_text_fusion",
            output_path=fusion_path,
            dynamic_batch=dynamic_batch,
            verify_ort=verify_ort,
            sample_inputs=tuple(samples),
        )
        written.append(fusion_path)

    return written


def _parse_positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a positive integer, got {value!r}."
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {parsed}.")
    return parsed


def _parse_batch_size(value: str) -> int | str:
    if value == "dynamic":
        return "dynamic"
    try:
        return _parse_positive_int(value)
    except argparse.ArgumentTypeError as exc:
        raise argparse.ArgumentTypeError(
            f"--batch-size must be a positive integer or 'dynamic', got {value!r}."
        ) from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="RhizomeResearch/embeddinggemma-2",
        help="Hub repository ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional Hub revision commit SHA.",
    )
    parser.add_argument(
        "--modalities",
        default="text,vision,audio",
        help="Comma-separated modalities to export (default: text,vision,audio).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write exported .onnx files.",
    )
    parser.add_argument(
        "--batch-size",
        type=_parse_batch_size,
        default=1,
        help="Static batch size (default: 1) or 'dynamic' for symbolic 'B'.",
    )
    parser.add_argument(
        "--text-len",
        type=_parse_positive_int,
        default=512,
        help="Static text sequence length (default: 512).",
    )
    parser.add_argument(
        "--vision-budget",
        type=int,
        default=280,
        choices=_DEFAULT_SPEC.supported_soft_tokens,
        help="NaFlex soft-token budget for vision/video (default: 280).",
    )
    parser.add_argument(
        "--audio-frames",
        type=_parse_positive_int,
        default=512,
        help="Static STFT frame count for audio (default: 512).",
    )
    parser.add_argument(
        "--truncate-dim",
        type=int,
        default=None,
        choices=(128, 256, 512, 768),
        help="Optional Matryoshka output width applied inside the graph.",
    )
    parser.add_argument(
        "--verify-ort",
        action="store_true",
        help="Run ONNX Runtime CPU parity verification (atol=1e-4, rtol=0).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    modalities = _normalize_modalities(
        [m.strip() for m in args.modalities.split(",") if m.strip()]
    )
    model = _load_model_for_export(
        args.source, revision=args.revision, modalities=modalities
    )
    export_embeddinggemma2_onnx(
        model,
        output_dir=args.output_dir.expanduser().resolve(),
        modalities=modalities,
        batch_size=args.batch_size,
        text_len=args.text_len,
        vision_budget=args.vision_budget,
        audio_frames=args.audio_frames,
        truncate_dim=args.truncate_dim,
        verify_ort=args.verify_ort,
    )


if __name__ == "__main__":
    main()
