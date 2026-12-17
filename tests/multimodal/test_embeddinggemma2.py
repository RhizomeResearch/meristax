"""Unit and integration tests for EmbeddingGemma 2, multi-tower finetuning, and mxq."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lignax
import numpy as np
import pytest

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.core.layers import with_attention_implementation
from meristax.core.layers.attention import _fused_attention, chunked_attention
from meristax.core.parameters import buffer_mask, trainable_mask
from meristax.multimodal.models import (
    EmbeddingGemma2,
    EmbeddingGemma2Input,
    embeddinggemma2,
    truncate_embeddings,
)
from meristax.multimodal.models.embeddinggemma2.audio import (
    ClippableLinear,
)
from meristax.multimodal.models.embeddinggemma2.text import (
    _block_local_sliding_attention,
)
from meristax.multimodal.models.embeddinggemma2.vision import (
    EmbeddingGemma2VisionTower,
)
from meristax.multimodal.preprocessing import collate_inputs
from meristax.serialization import (
    CheckpointLimits,
    _load_built_components,
    from_pretrained,
    save_model,
)


def _tiny_grid(w: int, h: int) -> jax.Array:
    gx, gy = jnp.meshgrid(
        jnp.arange(w, dtype=jnp.int32),
        jnp.arange(h, dtype=jnp.int32),
        indexing="xy",
    )
    return jnp.stack((gx, gy), axis=-1).reshape(-1, 2)


def _make_tiny_vision_tower(
    *, key: jax.Array | None = None
) -> EmbeddingGemma2VisionTower:
    return EmbeddingGemma2VisionTower(
        dim=16,
        out_dim=16,
        depth=1,
        intermediate_size=32,
        num_heads=2,
        head_dim=8,
        patch_size=2,
        pooling_kernel_size=3,
        position_embedding_size=16,
        attention_chunk_size=9,
        key=jr.PRNGKey(0) if key is None else key,
    )


def _make_tiny_model(
    *,
    key: jax.Array | None = None,
    with_vision: bool = True,
    with_audio: bool = True,
    text_depth: int = 4,
    vision_depth: int = 2,
    audio_depth: int = 3,
    sliding_window: int = 3,
    sliding_window_block_size: int = 4,
    full_attention_chunk_size: int = 4,
) -> EmbeddingGemma2:
    k = jr.PRNGKey(0) if key is None else key
    return EmbeddingGemma2(
        text_config={
            "vocab_size": 64,
            "dim": 16,
            "embedding_dim": 16,
            "depth": text_depth,
            "intermediate_size": 32,
            "num_heads": 2,
            "sliding_head_dim": 8,
            "sliding_num_kv_heads": 1,
            "full_head_dim": 8,
            "full_num_kv_heads": 1,
            "full_attention_interval": 2,
            "sliding_window": sliding_window,
            "ple_dim": 8,
            "mrl_dims": (4, 8, 16),
            "sliding_window_block_size": sliding_window_block_size,
            "full_attention_chunk_size": full_attention_chunk_size,
        },
        vision_config=(
            {
                "dim": 16,
                "out_dim": 16,
                "depth": vision_depth,
                "intermediate_size": 32,
                "num_heads": 2,
                "head_dim": 8,
                "patch_size": 2,
                "pooling_kernel_size": 3,
                "position_embedding_size": 16,
                "attention_chunk_size": 9,
            }
            if with_vision
            else None
        ),
        audio_config=(
            {
                "num_mel_bins": 16,
                "subsampling_conv_channels": (4, 4),
                "dim": 16,
                "output_proj_dims": 16,
                "out_dim": 16,
                "depth": audio_depth,
                "num_heads": 2,
                "ffn_mult": 2,
                "conv_kernel_size": 3,
                "attention_chunk_size": 4,
                "attention_context_left": 5,
                "attention_context_right": 0,
            }
            if with_audio
            else None
        ),
        image_token_id=60,
        audio_token_id=61,
        video_token_id=62,
        pad_token_id=0,
        key=k,
    )


def _make_tiny_input(
    *, key: jax.Array | None = None, uint8_vision: bool = False
) -> EmbeddingGemma2Input:
    k = jr.PRNGKey(1) if key is None else key
    k1, k2, k3 = jr.split(k, 3)
    # 1 image (18 patches -> 2 soft tokens), 2 video frames (9 valid + 9 pad each -> 1 soft token each),
    # 1 audio clip (16 frames -> 4 soft tokens). Interleaved order: <video> before <image> before <audio>.
    ids = jnp.array([2, 62, 5, 62, 60, 60, 7, 61, 61, 61, 61, 1], dtype=jnp.int32)
    mask = jnp.ones((12,), dtype=jnp.bool_)

    img_pv = (
        jr.randint(k1, (1, 18, 12), 0, 256, dtype=jnp.uint8)
        if uint8_vision
        else jr.uniform(k1, (1, 18, 12), dtype=jnp.float32)
    )
    img_pos = _tiny_grid(6, 3)[None]

    vid_pv_raw = (
        jr.randint(k2, (2, 9, 12), 0, 256, dtype=jnp.uint8)
        if uint8_vision
        else jr.uniform(k2, (2, 9, 12), dtype=jnp.float32)
    )
    vid_pv = jnp.pad(vid_pv_raw, ((0, 0), (0, 9), (0, 0)))
    vid_pos_one = jnp.pad(_tiny_grid(3, 3), ((0, 9), (0, 0)), constant_values=-1)
    vid_pos = jnp.stack((vid_pos_one, vid_pos_one), axis=0)

    aud_f = jr.normal(k3, (1, 16, 16), dtype=jnp.float32)
    aud_m = jnp.ones((1, 16), dtype=jnp.bool_)
    return EmbeddingGemma2Input(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=img_pv,
        image_position_ids=img_pos,
        video_pixel_values=vid_pv,
        video_position_ids=vid_pos,
        audio_features=aud_f,
        audio_mask=aud_m,
    )


def test_sliding_window_dense_vs_block_local_equivalence():
    q = jr.normal(jr.PRNGKey(10), (4, 21, 8))
    k = jr.normal(jr.PRNGKey(11), (2, 21, 8))
    v = jr.normal(jr.PRNGKey(12), (2, 21, 8))
    key_valid = jnp.arange(21) < 17
    w = 3

    positions = jnp.arange(21)
    band = jnp.abs(positions[:, None] - positions[None, :]) <= w
    allowed = (band & key_valid[None, :])[None, :, :]

    dense = chunked_attention(
        q, k, v, allowed=allowed, chunk_size=21, scale=1.0, inference=True
    )
    local = _block_local_sliding_attention(
        q, k, v, key_valid, sliding_window=w, block_size=4, inference=True
    )
    np.testing.assert_allclose(
        np.asarray(local), np.asarray(dense), rtol=1e-5, atol=1e-5
    )

    # Verify rematerialized (inference=False) gradients match non-remat gradients.
    def loss(q_in, inf):
        return jnp.sum(
            _block_local_sliding_attention(
                q_in, k, v, key_valid, sliding_window=w, block_size=4, inference=inf
            )
        )

    g_no_remat = jax.grad(lambda q_in: loss(q_in, True))(q)
    g_remat = jax.grad(lambda q_in: loss(q_in, False))(q)
    np.testing.assert_allclose(
        np.asarray(g_remat), np.asarray(g_no_remat), rtol=1e-5, atol=1e-5
    )


def test_vision_spatial_pool_matches_one_hot_and_uint8_vs_float():
    tower = _make_tiny_vision_tower()
    # 18 valid patches (6x3) + 9 padded patches = 27 patches -> S_max = 3 (2 valid, 1 pad).
    pv_u8 = jr.randint(jr.PRNGKey(1), (18, 12), 0, 256, dtype=jnp.uint8)
    pv_u8 = jnp.pad(pv_u8, ((0, 9), (0, 0)))
    pv_f32 = pv_u8.astype(jnp.float32) * (1.0 / 255.0)
    pos = jnp.pad(_tiny_grid(6, 3), ((0, 9), (0, 0)), constant_values=-1)

    out_u8 = tower(pv_u8, pos, inference=True)
    out_f32 = tower(pv_f32, pos, inference=True)
    np.testing.assert_allclose(
        np.asarray(out_u8), np.asarray(out_f32), rtol=1e-5, atol=1e-5
    )
    assert np.all(np.asarray(out_u8[2]) == 0.0)
    assert np.array_equal(
        np.asarray(tower.soft_token_mask(pos)), np.array([True, True, False])
    )

    # The reference averages the nine patches in each spatial cell even
    # when the input rows are permuted or followed by padding.
    pos = jnp.pad(_tiny_grid(6, 6), ((0, 9), (0, 0)), constant_values=-1)
    hidden = jr.normal(jr.PRNGKey(2), (45, 16))
    cells = pos[:, 0] // 3 + 2 * (pos[:, 1] // 3)
    weights = (np.asarray(cells)[:, None] == np.arange(5)) / 9.0
    expected = (weights.T @ np.asarray(hidden)) * (16**0.5)
    for order in (jnp.arange(45), jr.permutation(jr.PRNGKey(3), 45)):
        indices, _ = tower._pool_indices(pos[order])
        actual = tower._pool(hidden[order], indices)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_text_pooling_excludes_nonfinite_padding_from_values_and_gradients():
    model = eqx.filter_eval_shape(_make_tiny_model, with_vision=False, with_audio=False)
    rows = np.zeros((3, 16), dtype=np.float32)
    rows[0, 0], rows[1], rows[2, 1] = 3, np.nan, 4
    valid = jnp.array([True, False, True])

    def first_coordinate(x):
        return model.text_model.pool_and_normalize(x, valid)[0]

    value, grad = jax.value_and_grad(first_coordinate)(jnp.asarray(rows, jnp.bfloat16))
    # d(x / hypot(x, y)) at the valid sum (3, 4) is (16, -12) / 125.
    expected = np.zeros_like(rows)
    expected[[0, 2], :2] = np.array([16, -12]) / 125
    assert float(value) == pytest.approx(3 / 5, rel=4e-3)
    np.testing.assert_allclose(grad.astype(jnp.float32), expected, rtol=4e-3)


def test_bfloat16_out_of_box_audio_uint8_vision_mrl_and_zero_vector_grads():
    model_f32 = _make_tiny_model(key=jr.PRNGKey(5))
    model_bf16 = jax.tree.map(
        lambda x: x.astype(jnp.bfloat16) if eqx.is_inexact_array(x) else x,
        model_f32,
    )
    # Default host types: uint8 vision/video + float32 audio STFT on bfloat16 model!
    inp = _make_tiny_input(key=jr.PRNGKey(6), uint8_vision=True)
    emb = model_bf16(inp, inference=True)
    assert emb.dtype == jnp.bfloat16
    assert emb.shape == (16,)
    assert jnp.all(jnp.isfinite(emb))
    np.testing.assert_allclose(
        float(jnp.linalg.norm(emb.astype(jnp.float32))), 1.0, atol=1e-2
    )

    # MRL truncation inside __call__ matches standalone truncate_embeddings.
    emb8 = model_bf16(inp, truncate_dim=8, inference=True)
    assert emb8.shape == (8,) and emb8.dtype == jnp.bfloat16
    standalone = truncate_embeddings(emb, 8, allowed_dims=(4, 8, 16))
    np.testing.assert_allclose(
        np.asarray(emb8, dtype=np.float32),
        np.asarray(standalone, dtype=np.float32),
        atol=1e-2,
    )

    # Zero-vector / all-masked input has finite forward AND finite bfloat16 gradients.
    zero_inp = EmbeddingGemma2Input(
        input_ids=jnp.zeros((6,), dtype=jnp.int32),
        attention_mask=jnp.zeros((6,), dtype=jnp.bool_),
    )

    def zero_loss(m):
        return jnp.sum(m(zero_inp, inference=False).astype(jnp.float32))

    val, grads = eqx.filter_value_and_grad(zero_loss)(model_bf16)
    assert jnp.isfinite(val)
    assert all(
        bool(jnp.all(jnp.isfinite(leaf)))
        for leaf in jax.tree.leaves(grads)
        if eqx.is_inexact_array(leaf)
    )

    # Direct zero-vector gradient of truncate_embeddings in bfloat16.
    g_trunc = jax.grad(
        lambda z: jnp.sum(
            truncate_embeddings(z, 4, allowed_dims=(4, 8)).astype(jnp.float32)
        )
    )(jnp.zeros((8,), dtype=jnp.bfloat16))
    assert jnp.all(jnp.isfinite(g_trunc))


# A batched dot and a per-frame dot can select different TF32 kernels.
@jax.default_matmul_precision("highest")
def test_checkpoint_remat_and_frame_chunking_gradients():
    model = _make_tiny_model(key=jr.PRNGKey(7))
    inp = _make_tiny_input(key=jr.PRNGKey(8))

    def loss_fn(m, *, ckpt: bool, fcs: int | None):
        return jnp.sum(
            m(inp, checkpoint=ckpt, frame_chunk_size=fcs, inference=False).astype(
                jnp.float32
            )
        )

    # Compile both training paths so the checkpoint boundary does not also
    # compare eager arithmetic against a fused backward pass.
    step = eqx.filter_jit(eqx.filter_value_and_grad(loss_fn))
    v1, g1 = step(model, ckpt=False, fcs=None)
    v2, g2 = step(model, ckpt=True, fcs=1)
    np.testing.assert_allclose(float(v1), float(v2), rtol=1e-5, atol=1e-5)
    for l1, l2 in zip(jax.tree.leaves(g1), jax.tree.leaves(g2), strict=True):
        if eqx.is_inexact_array(l1):
            np.testing.assert_allclose(
                np.asarray(l1), np.asarray(l2), rtol=1e-4, atol=1e-4
            )


def test_float16_factory_and_missing_tower_guards():
    with pytest.raises(ValueError, match="float16"):
        embeddinggemma2(pretrained=True, dtype=jnp.float16)
    with pytest.raises(ValueError, match="bare string"):
        embeddinggemma2(modalities="text")
    with pytest.raises(ValueError, match="Video reuses 'vision'"):
        embeddinggemma2(modalities=("text", "video"))
    with pytest.raises(ValueError, match="must include 'text'"):
        embeddinggemma2(modalities=("vision",))
    with pytest.raises(ValueError, match="need pretrained=True"):
        embeddinggemma2(pretrained=False, dtype=jnp.float32)
    with pytest.raises(ValueError, match="do not accept configuration overrides"):
        embeddinggemma2(pretrained=True, text_config={"dim": 16})

    text_only = _make_tiny_model(with_vision=False, with_audio=False)
    assert text_only.modalities == ("text",)
    inp = _make_tiny_input()
    with pytest.raises(ValueError, match="vision tower"):
        text_only(inp, inference=True)
    with pytest.raises(ValueError, match="audio tower"):
        text_only.encode_audio(inp.audio_features[0], inp.audio_mask[0], inference=True)

    # float16 input rejected at entry.
    with pytest.raises(ValueError, match="float16"):
        text_only.text_model(
            jnp.zeros((4, 16), dtype=jnp.float16),
            jnp.ones((4,), dtype=jnp.bool_),
            inference=True,
        )


def test_save_model_roundtrip_and_cumulative_checkpoint_limits(tmp_path, monkeypatch):
    # Full and selective subsets round-trip cleanly via model.model_config.
    for with_v, with_a in ((False, False), (True, False), (True, True)):
        model = _make_tiny_model(with_vision=with_v, with_audio=with_a)
        ckpt_dir = tmp_path / f"v{int(with_v)}_a{int(with_a)}"
        save_model(ckpt_dir, model, model.model_config)
        reloaded = from_pretrained(ckpt_dir)
        assert isinstance(reloaded, EmbeddingGemma2)
        assert reloaded.modalities == model.modalities
        text_in = EmbeddingGemma2Input(
            input_ids=jnp.array([2, 4, 5, 1], dtype=jnp.int32),
            attention_mask=jnp.ones((4,), dtype=jnp.bool_),
        )
        np.testing.assert_array_equal(
            np.asarray(reloaded(text_in, inference=True)),
            np.asarray(model(text_in, inference=True)),
        )

    # Pre-allocation cumulative CheckpointLimits across multiple components!
    text_m = _make_tiny_model(with_vision=False, with_audio=False)
    vision_m = _make_tiny_vision_tower()
    t_dir = tmp_path / "comp_text"
    v_dir = tmp_path / "comp_vision"
    save_model(t_dir, text_m, text_m.model_config)
    save_model(v_dir, vision_m, vision_m.model_config)

    from meristax import _hub

    local_map = {"tiny_eg2_text": t_dir, "tiny_eg2_vision": v_dir}
    monkeypatch.setattr(
        _hub,
        "pinned_source",
        lambda variant, revision=None: local_map[variant],
    )

    components = [
        (
            lambda: _make_tiny_model(with_vision=False, with_audio=False),
            "tiny_eg2_text",
        ),
        (_make_tiny_vision_tower, "tiny_eg2_vision"),
    ]
    loaded_t, loaded_v = _load_built_components(
        components,
        revision=None,
        verify=None,
        limits=None,
        inference_mode=True,
        dtype=None,
        device=None,
        ignore_mismatched_head=False,
    )
    assert isinstance(loaded_t, EmbeddingGemma2)
    assert isinstance(loaded_v, EmbeddingGemma2VisionTower)

    # Combined max_shard_count=1 rejects 2 single-shard components before allocation.
    with pytest.raises(ValueError, match="max_shard_count"):
        _load_built_components(
            components,
            revision=None,
            verify=None,
            limits=CheckpointLimits(max_shard_count=1),
            inference_mode=True,
            dtype=None,
            device=None,
            ignore_mismatched_head=False,
        )

    # Combined max_tensor_count rejects sum > limit even when each component fits.
    t_count = len([x for x in jax.tree.leaves(text_m) if eqx.is_array(x)])
    v_count = len([x for x in jax.tree.leaves(vision_m) if eqx.is_array(x)])
    tight_tensors = max(t_count, v_count)
    with pytest.raises(ValueError, match="max_tensor_count"):
        _load_built_components(
            components,
            revision=None,
            verify=None,
            limits=CheckpointLimits(max_tensor_count=tight_tensors),
            inference_mode=True,
            dtype=None,
            device=None,
            ignore_mismatched_head=False,
        )


def test_cudnn_vision_only_switching_and_fused_attention_scale_guard():
    model = _make_tiny_model()
    switched = with_attention_implementation(model, "cudnn")
    assert all(b.attn.implementation == "cudnn" for b in switched.vision_tower.blocks)
    assert switched.vision_tower.model_config["implementation"] == "cudnn"
    assert not any(
        hasattr(b.attn, "implementation") for b in switched.text_model.blocks
    )
    assert not any(
        hasattr(b.attn, "implementation") for b in switched.audio_tower.blocks
    )

    # Verify _fused_attention scale=1.0 + key_value_seq_lengths matches chunked_attention.
    q = jr.normal(jr.PRNGKey(20), (2, 18, 8), dtype=jnp.bfloat16)
    k = jr.normal(jr.PRNGKey(21), (2, 18, 8), dtype=jnp.bfloat16)
    v = jr.normal(jr.PRNGKey(22), (2, 18, 8), dtype=jnp.bfloat16)
    valid = jnp.arange(18) < 12

    ref = chunked_attention(
        q, k, v, allowed=valid[None, None, :], chunk_size=9, scale=1.0, inference=True
    )
    fused = _fused_attention(
        q, k, v, scale=1.0, key_value_seq_lengths=jnp.int32(12), implementation="xla"
    )
    np.testing.assert_allclose(
        np.asarray(fused[:, :12], dtype=np.float32),
        np.asarray(ref[:, :12], dtype=np.float32),
        rtol=2e-2,
        atol=2e-2,
    )

    # cuDNN head_dim guard triggers after bfloat16 check.
    wide_q = jnp.zeros((2, 8, 256), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="head_dim <= 128"):
        _fused_attention(wide_q, wide_q, wide_q, implementation="cudnn")


def test_multitower_finetune_depth_scope_llrd_peft_partial_and_probe():
    model = _make_tiny_model(text_depth=4, vision_depth=2, audio_depth=3)

    # Buffers (layer_scalar + ClippableLinear bounds) excluded from trainable_mask.
    bmask = buffer_mask(model)
    tmask = trainable_mask(model)
    assert bmask.text_model.blocks[0].layer_scalar is True
    assert tmask.text_model.blocks[0].layer_scalar is False
    assert bmask.audio_tower.blocks[0].ffn1.fc1.input_min is True
    assert tmask.audio_tower.blocks[0].ffn1.fc1.input_min is False

    # LLRD scopes each tower's blocks and projectors independently.
    llrd_plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(mode="full"),
        labels=mxft.LLRDConfig(decay=0.8),
    )
    group_names = set(llrd_plan.group_specs)
    assert any(g.startswith("text_block_00") for g in group_names)
    assert any(g.startswith("vision_block_00") for g in group_names)
    assert any(g.startswith("audio_block_00") for g in group_names)
    assert any(g.startswith("vision_projector") for g in group_names)
    assert any(g.startswith("audio_projector") for g in group_names)

    # Uniform-LR LoRA+ preserves lora_A/lora_B prefixes AND scopes per tower!
    lora_model = mxft.apply_lora(
        model,
        mxft.LoRAConfig(
            rank=2,
            alpha=4.0,
            target=mxft.TargetSpec(tags_any=("attention.q", "attention.proj")),
        ),
        key=jr.PRNGKey(5),
    )
    lora_plan = mxft.prepare_finetune(
        lora_model,
        trainable=mxft.TrainableSpec(mode="peft"),
        labels=mxft.LLRDConfig(decay=1.0),
    )
    assert "lora_A_text_decay" in lora_plan.group_specs
    assert "lora_B_text_decay" in lora_plan.group_specs
    assert "lora_A_vision_decay" in lora_plan.group_specs
    assert "lora_B_audio_decay" in lora_plan.group_specs
    assert "multimodal.vision" in lora_plan.group_specs["lora_A_vision_decay"].tags

    def _trainable_paths(plan) -> set[str]:
        return {
            mxft.path_to_str(info.path)
            for info in jax.tree.leaves(plan.param_info)
            if isinstance(info, mxft.ParamInfo) and info.trainable
        }

    # partial_ft_last_k_blocks (integer k, per-scope clamping, overflow error, and "one_third").
    p1 = mxft.partial_ft_last_k_blocks(model, k=1)
    trained_paths = _trainable_paths(p1)
    assert any(p.startswith("text_model.blocks.3.") for p in trained_paths)
    assert not any(p.startswith("text_model.blocks.2.") for p in trained_paths)
    assert any(p.startswith("vision_tower.blocks.1.") for p in trained_paths)
    assert not any(p.startswith("vision_tower.blocks.0.") for p in trained_paths)
    assert any(p.startswith("audio_tower.blocks.2.") for p in trained_paths)
    assert not any(p.startswith("audio_tower.blocks.1.") for p in trained_paths)

    p3 = mxft.partial_ft_last_k_blocks(model, k=3)
    p3_paths = _trainable_paths(p3)
    assert any(p.startswith("text_model.blocks.1.") for p in p3_paths)
    assert not any(p.startswith("text_model.blocks.0.") for p in p3_paths)
    assert any(p.startswith("vision_tower.blocks.0.") for p in p3_paths)
    assert any(p.startswith("vision_tower.blocks.1.") for p in p3_paths)
    assert any(p.startswith("audio_tower.blocks.0.") for p in p3_paths)

    with pytest.raises(ValueError, match="k=5 exceeds 4 transformer blocks"):
        mxft.partial_ft_last_k_blocks(model, k=5)

    p_third = mxft.partial_ft_last_k_blocks(model, k="one_third")
    third_paths = _trainable_paths(p_third)
    assert any(p.startswith("text_model.blocks.3.") for p in third_paths)
    assert any(p.startswith("vision_tower.blocks.1.") for p in third_paths)
    assert any(p.startswith("audio_tower.blocks.2.") for p in third_paths)

    # partial_unfreeze and masks.py partial/surgical (target=None) work per tower scope.
    pu = mxft.partial_unfreeze(model, mxft.PartialUnfreezeConfig(fraction=0.5))
    pu_paths = _trainable_paths(pu)
    assert any(p.startswith("text_model.blocks.2.") for p in pu_paths)
    assert any(p.startswith("vision_tower.blocks.1.") for p in pu_paths)

    m_part = mxft.make_trainable_filter(
        model, mxft.TrainableSpec(mode="partial", depth_range=None)
    )
    assert any(jax.tree.leaves(m_part.text_model.blocks[3]))
    assert not any(jax.tree.leaves(m_part.text_model.blocks[0]))
    assert any(jax.tree.leaves(m_part.vision_tower.blocks[1]))
    assert any(jax.tree.leaves(m_part.audio_tower.blocks[2]))

    for shift, expected_blocks in (
        ("input", (0, 0, 0)),
        ("feature", (2, 1, 1)),
        ("output", (3, 1, 2)),
    ):
        m_surg = mxft.make_trainable_filter(
            model, mxft.TrainableSpec(mode="surgical", method_name=shift)
        )
        t_idx, v_idx, a_idx = expected_blocks
        assert [
            i for i, b in enumerate(m_surg.text_model.blocks) if any(jax.tree.leaves(b))
        ] == [t_idx]
        assert [
            i
            for i, b in enumerate(m_surg.vision_tower.blocks)
            if any(jax.tree.leaves(b))
        ] == [v_idx]
        assert [
            i
            for i, b in enumerate(m_surg.audio_tower.blocks)
            if any(jax.tree.leaves(b))
        ] == [a_idx]

    # make_linear_probe keeps text_model.embedding_projection intact (not tagged "head").
    probe = mxft.make_linear_probe(
        model, in_features=16, out_features=5, key=jr.PRNGKey(9)
    )
    assert hasattr(probe.backbone.text_model, "embedding_projection")
    inp = _make_tiny_input()
    logits = probe(inp, inference=True)
    assert logits.shape == (5,) and jnp.all(jnp.isfinite(logits))


def test_default_feature_spec_dotted_mask_field_and_mask_polarity():
    model = _make_tiny_model(with_vision=True, with_audio=True)
    inp = _make_tiny_input()

    # extract_features uses default_feature_spec() automatically on composite and subtowers.
    auto_out = mxft.extract_features(model, inp, inference=True)
    direct_out = model(inp, inference=True)
    np.testing.assert_allclose(np.asarray(auto_out), np.asarray(direct_out), atol=1e-6)

    v_auto = mxft.extract_features(
        model.vision_tower,
        inp.pixel_values[0],
        inp.image_position_ids[0],
        inference=True,
    )
    assert v_auto.shape == (2, 16)

    a_auto = mxft.extract_features(
        model.audio_tower,
        inp.audio_features[0],
        inp.audio_mask[0],
        inference=True,
    )
    assert a_auto.shape == (4, 16)

    # Token-level probing with dotted mask_field="inputs.attention_mask" and mask_polarity="valid".
    padded_inp = EmbeddingGemma2Input(
        input_ids=jnp.array([2, 4, 5, 1, 0, 0], dtype=jnp.int32),
        attention_mask=jnp.array(
            [True, True, True, True, False, False], dtype=jnp.bool_
        ),
    )
    spec = mxft.FeatureSpec(
        "features",
        "BTC",
        "all",
        "mean_token",
        mask_field="inputs.attention_mask",
        mask_polarity="valid",
    )
    tok_feats = model.features(padded_inp, inference=True)
    expected_mean = jnp.mean(tok_feats[:4], axis=0)
    probed = mxft.extract_features(model, padded_inp, feature_spec=spec, inference=True)
    np.testing.assert_allclose(np.asarray(probed), np.asarray(expected_mean), atol=1e-6)

    # Invalid mask_polarity combinations rejected.
    with pytest.raises(ValueError, match="mask_polarity"):
        mxft.FeatureSpec("features", "BTC", "all", "mean_token", mask_polarity="valid")
    with pytest.raises(ValueError, match="mask_polarity"):
        mxft.FeatureSpec("features", "BTC", "all", "mean_token", mask_polarity="bogus")  # type: ignore[arg-type]

    # Backward-compatible version-2 FeatureSpec payload decoding (no mask_polarity key).
    from meristax.finetune.serialization import (
        _feature_spec_from_payload,
        _feature_spec_to_payload,
    )

    payload = _feature_spec_to_payload(spec)
    assert payload is not None
    assert payload["value"]["mask_polarity"] == "valid"
    legacy_payload = {
        "codec": payload["codec"],
        "version": payload["version"],
        "value": {k: v for k, v in payload["value"].items() if k != "mask_polarity"},
    }
    legacy_copy = dict(legacy_payload["value"])
    decoded = _feature_spec_from_payload(legacy_payload)
    assert decoded is not None and decoded.mask_polarity == "padding"
    assert legacy_payload["value"] == legacy_copy  # input dict not mutated


def test_clippable_linear_peft_dropout_and_design03_quantization_roundtrip(tmp_path):
    model = _make_tiny_model(text_depth=2, vision_depth=1, audio_depth=1)
    inp = _make_tiny_input()

    # 1. PEFT with dropout wrapping ClippableLinear.linear in audio tower.
    wrapped = mxft.apply_lora(
        model,
        mxft.LoRAConfig(
            rank=2,
            alpha=4.0,
            dropout=0.1,
            target=mxft.TargetSpec(tags_all=("multimodal.audio", "mlp.fc1")),
        ),
        key=jr.PRNGKey(30),
    )
    assert isinstance(wrapped.audio_tower.blocks[0].ffn1.fc1, ClippableLinear)
    assert wrapped.audio_tower.blocks[0].ffn1.fc1._needs_key is True
    out_train = wrapped(inp, key=jr.PRNGKey(31), inference=False)
    out_eval = wrapped(inp, key=None, inference=True)
    assert jnp.all(jnp.isfinite(out_train)) and jnp.all(jnp.isfinite(out_eval))

    # 2. Design 03 weight quantization (mxq.weight_plan + call_resolved + prepare_fixed_codes + save/load).
    q_plan = mxq.weight_plan(
        model,
        lignax.presets.w8_per_channel,
        target=mxft.TargetSpec(tags_any=("multimodal.audio", "multimodal.text")),
        min_in_features=4,
    )
    q_model = lignax.convert(lignax.prepare(model, q_plan))
    out_q = mxq.call_resolved(
        q_model, lambda m: m(inp, inference=True), checkpoint=True
    )
    assert out_q.shape == (16,) and jnp.all(jnp.isfinite(out_q))

    # Fixed-code QAT/QLoRA path + uniform-LR quant_scale tower scoping.
    fixed_model = mxq.prepare_fixed_codes(q_model)
    out_fixed = mxq.call_resolved(
        fixed_model, lambda m: m(inp, inference=True), checkpoint=True
    )
    assert jnp.all(jnp.isfinite(out_fixed))

    fixed_plan = mxft.prepare_finetune(
        fixed_model,
        trainable=mxft.quant_scales_trainable_spec(),
        labels=mxft.LLRDConfig(decay=1.0),
    )
    assert "quant_scale_audio_no_decay" in fixed_plan.group_specs
    assert "quant_scale_text_no_decay" in fixed_plan.group_specs

    # Save and reload packed quantized model round-trip.
    q_dir = tmp_path / "quantized_eg2"
    save_model(q_dir, q_model, q_model.model_config)
    reloaded_q = from_pretrained(q_dir)
    out_reloaded = mxq.call_resolved(reloaded_q, lambda m: m(inp, inference=True))
    np.testing.assert_allclose(np.asarray(out_reloaded), np.asarray(out_q), atol=1e-5)


@pytest.mark.parametrize(
    ("modalities", "extra_kwargs", "match"),
    [
        (
            ("text",),
            {"vision_config": {"dim": 16, "out_dim": 16, "depth": 1}},
            "vision_config cannot be set",
        ),
        (("text", "vision"), {"vision_config": None}, "vision_config cannot be None"),
        (
            ("text",),
            {"audio_config": {"dim": 16, "out_dim": 16, "depth": 1}},
            "audio_config cannot be set",
        ),
        (("text", "audio"), {"audio_config": None}, "audio_config cannot be None"),
    ],
)
def test_non_pretrained_modalities_config_conflicts(
    modalities: tuple[str, ...],
    extra_kwargs: dict[str, object],
    match: str,
):
    base_text_config = {
        "vocab_size": 32,
        "dim": 16,
        "embedding_dim": 16,
        "depth": 1,
        "mrl_dims": (16,),
    }
    with pytest.raises(ValueError, match=match):
        embeddinggemma2(
            pretrained=False,
            modalities=modalities,
            text_config=base_text_config,
            **extra_kwargs,
        )


@jax.default_matmul_precision("highest")
def test_traced_inference_and_mixed_batch_grad():
    # Traced/non-bool inference flags raise TypeError rather than silently skipping remat.
    model = _make_tiny_model(text_depth=2, vision_depth=1, audio_depth=1)
    inp = _make_tiny_input()
    with pytest.raises(TypeError, match="inference must be a Python bool or None"):
        model(inp, inference=jnp.asarray(False))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="inference must be a Python bool or None"):
        _block_local_sliding_attention(
            jnp.ones((2, 8, 4), dtype=jnp.float32),
            jnp.ones((1, 8, 4), dtype=jnp.float32),
            jnp.ones((1, 8, 4), dtype=jnp.float32),
            jnp.ones((8,), dtype=jnp.bool_),
            sliding_window=2,
            block_size=4,
            inference=jnp.asarray(False),  # type: ignore[arg-type]
        )

    # Mixed-modality collated batch with dummy all-padded slots under vmap + grad.
    text_only_inp = EmbeddingGemma2Input(
        input_ids=np.array([2, 4, 5, 6, 1], dtype=np.int32),
        attention_mask=np.ones((5,), dtype=bool),
    )
    np_full_inp = EmbeddingGemma2Input(
        input_ids=np.asarray(inp.input_ids),
        attention_mask=np.asarray(inp.attention_mask),
        pixel_values=np.asarray(inp.pixel_values),
        image_position_ids=np.asarray(inp.image_position_ids),
        video_pixel_values=np.asarray(inp.video_pixel_values),
        video_position_ids=np.asarray(inp.video_position_ids),
        audio_features=np.asarray(inp.audio_features),
        audio_mask=np.asarray(inp.audio_mask),
    )
    collated = jax.tree.map(
        jnp.asarray,
        collate_inputs(
            [np_full_inp, text_only_inp], text_pad_multiple=16, audio_pad_multiple=16
        ),
    )

    def loss_fn(m: EmbeddingGemma2) -> jax.Array:
        embs = jax.vmap(lambda x: m(x, inference=False))(collated)
        return jnp.sum(embs**2)

    val, grads = eqx.filter_value_and_grad(loss_fn)(model)
    assert jnp.isfinite(val)
    assert all(
        bool(jnp.all(jnp.isfinite(leaf)))
        for leaf in jax.tree.leaves(eqx.filter(grads, eqx.is_array))
    )

    batched_eval = jax.vmap(lambda x: model(x, inference=True))(collated)
    pure_text_eval = model(
        EmbeddingGemma2Input(
            input_ids=jnp.asarray(text_only_inp.input_ids),
            attention_mask=jnp.asarray(text_only_inp.attention_mask),
        ),
        inference=True,
    )
    np.testing.assert_allclose(
        np.asarray(batched_eval[1]), np.asarray(pure_text_eval), atol=1e-5
    )

    # Non-canonical interleaved order (<|audio|> ... <|video|> ... <|image|>) splices all 3 streams.
    interleaved = EmbeddingGemma2Input(
        input_ids=jnp.array(
            [2, 61, 61, 61, 61, 4, 62, 62, 5, 60, 60, 1], dtype=jnp.int32
        ),
        attention_mask=jnp.ones((12,), dtype=jnp.bool_),
        pixel_values=inp.pixel_values,
        image_position_ids=inp.image_position_ids,
        video_pixel_values=inp.video_pixel_values,
        video_position_ids=inp.video_position_ids,
        audio_features=inp.audio_features,
        audio_mask=inp.audio_mask,
    )
    base_interleaved = model(interleaved, inference=True)
    perturbed_audio = interleaved._replace(
        audio_features=inp.audio_features + jnp.float32(2.0)
    )
    perturbed_video = interleaved._replace(
        video_pixel_values=1.0 - inp.video_pixel_values
    )
    assert not np.allclose(
        np.asarray(base_interleaved),
        np.asarray(model(perturbed_audio, inference=True)),
        atol=1e-4,
    )
    assert not np.allclose(
        np.asarray(base_interleaved),
        np.asarray(model(perturbed_video, inference=True)),
        atol=1e-4,
    )


def test_calibration_counts_follow_tower_masks_through_pooling_and_stride():
    net = _make_tiny_model(text_depth=1, vision_depth=1, audio_depth=1)
    inp = _make_tiny_input()

    def forward(m, a, b):
        return jax.vmap(lambda i, j: m(i, j, inference=True))(a, b)

    def counts(tower, x, mask):
        plan = mxq.activation_plan(
            tower,
            lignax.presets.a8_static_per_tensor,
            include_qkv_inputs=True,
            include_conv_outputs=True,
            include_embeddings=True,
            include_head=True,
        )
        _, report = mxq.calibrate_activations(
            tower,
            plan,
            forward,
            [(x, mask)],
        )
        return {s.path: s.sample_count for s in report.sites}

    vision = counts(net.vision_tower, inp.video_pixel_values, inp.video_position_ids)
    assert vision["patch_embed.quantizer"] == 2 * 9 * 12
    assert vision["projector.proj.quantizer"] == 2 * 16
    mask = inp.audio_mask.at[0, 4].set(False)
    audio = counts(net.audio_tower, inp.audio_features, mask)
    assert audio["output_proj.quantizer"] == 3 * 16
    assert audio["stem.layer0.conv.quantizer"] == 15 * 16
    assert (
        audio["stem.layer1.conv.output_quantizer"]
        == 3 * 4 * net.audio_tower.stem.layer1.conv.out_channels
    )

    # The vision block operates on patches, before its projector pools them.
    text = jr.normal(jr.key(3), (2, 5, 16))
    valid = jnp.arange(5) < jnp.array([[3], [4]])
    plan = lignax.QuantPlan(
        (lignax.Rule("blocks.0.mlp.down.weight", spec=lignax.presets.w4_per_channel),)
    )
    for tower, x, positions, observed in (
        (net.vision_tower, inp.video_pixel_values, inp.video_position_ids, 18),
        (net.text_model, text, valid, 7),
    ):
        _, report = mxq.reconstruct_blocks(
            tower,
            plan,
            forward,
            [(x, positions)],
            config=mxq.ReconstructionConfig(num_steps=1),
        )
        [entry] = report.blocks
        assert entry.valid_mask_active and entry.observed_elements == observed * 16
        assert entry.excluded_elements == (x.shape[0] * x.shape[1] - observed) * 16
