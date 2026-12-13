# Multimodal Models (`meristax.multimodal`)

`meristax.multimodal` hosts architectures that fuse multiple modalities inside a single Equinox PyTree, alongside
JAX-free host preprocessing helpers (`meristax.multimodal.preprocessing`, lazily re-exported from the package root). Its
first model family is **EmbeddingGemma 2**, which maps text (including code), variable-aspect images, audio, and
timestamped video into a shared 768-dimensional L2-normalized embedding space with Matryoshka Representation Learning
(MRL) truncation (`512`, `256`, `128`).

Dataset pipelines, shuffling, Arrow caching, Grain worker pools, and compressed media decoding (MP4, WebM, MP3, FLAC)
stay outside Meristax—owned by your data loader (for example Hugging Face `datasets` or sibling library `xylax`). This
guide shows how to run EmbeddingGemma 2 offline and with pretrained weights, format prompts, preprocess
images/audio/video on the host, load datasets into batched `EmbeddingGemma2Input` streams, fine-tune multiple towers
with `meristax.finetune` (`mxft`), and quantize weights with `meristax.quantize` (`mxq`).

## Install

Host preprocessing and tokenization never import JAX, Equinox, PyTorch, or TensorFlow. Choose the extra matching the
modalities you run:

| Extra        | Installs                         | Needed for                                                |
| ------------ | -------------------------------- | --------------------------------------------------------- |
| `tokenizers` | `tokenizers>=0.22.2`             | Text-only EmbeddingGemma 2 (`EmbeddingGemma2Tokenizer`)   |
| `multimodal` | `meristax[tokenizers]`, `pillow` | Images, video frames, and full multimodal `prepare_input` |

```bash
pip install "meristax[tokenizers]"   # text-only embeddings
pip install "meristax[multimodal]"   # text + image + audio + video
```

## Input and Endpoint Contract

Every `EmbeddingGemma2` endpoint processes one unbatched example packed in `EmbeddingGemma2Input` (a `typing.NamedTuple`
PyTree whose `attention_mask` and `audio_mask` use `True = valid` polarity):

| Field                | Shape / Dtype                                    | Notes                                                          |
| -------------------- | ------------------------------------------------ | -------------------------------------------------------------- |
| `input_ids`          | `int32 (L,)`                                     | Token IDs (`L <= 8192`), with media placeholder IDs in-place   |
| `attention_mask`     | `bool (L,)`                                      | `True` marks real tokens, `False` marks padding                |
| `pixel_values`       | `uint8` or float `(I, N_img, 768)` or `None`     | NaFlex image patches (`uint8 [0, 255]` rescaled on-device)     |
| `image_position_ids` | `int32 (I, N_img, 2)` or `None`                  | `(x, y)` patch coordinates; `(-1, -1)` marks padding           |
| `video_pixel_values` | `uint8` or float `(F, N_vid, 768)` or `None`     | Pre-decoded video frame patches (`F <= 32`)                    |
| `video_position_ids` | `int32 (F, N_vid, 2)` or `None`                  | Per-frame `(x, y)` patch coordinates; `(-1, -1)` marks padding |
| `audio_features`     | `float32` / `bfloat16 (A, T_max, 128)` or `None` | 128-bin HTK log-mel STFT frames (16 kHz)                       |
| `audio_mask`         | `bool (A, T_max)` or `None`                      | `True` marks real STFT frames                                  |

| Endpoint                                                          | Returns                                                      |
| ----------------------------------------------------------------- | ------------------------------------------------------------ |
| `model(inputs, *, truncate_dim=None, frame_chunk_size=None, ...)` | `(D,)` L2-normalized embedding (`D = 768` or `truncate_dim`) |
| `model.features(inputs, *, frame_chunk_size=None, ...)`           | `(L, 768)` projected token states before pooling             |
| `model.encode_text(input_ids, attention_mask, *, ...)`            | `(D,)` L2-normalized text-only embedding                     |
| `model.encode_vision(pixel_values, pixel_position_ids, ...)`      | `(S_max, 512)` pooled vision soft tokens for one image/frame |
| `model.encode_audio(audio_features, audio_mask, ...)`             | `(A_out, 512)` Conformer soft tokens for one audio clip      |
| `model.encode_with_embeds(input_ids, attention_mask, ...)`        | `(D,)` L2-normalized embedding from pre-encoded soft tokens  |

All endpoints accept `checkpoint: bool = False`, `key=None`, and `inference=None` (`inference=True` runs key-free).
`float16` weights and inputs are rejected with `ValueError` because the USM Conformer overflows `float16`; use
`bfloat16` or `float32`.

## Quickstart: Run a Tiny `EmbeddingGemma2` Offline

Construct a small synthetic `EmbeddingGemma2` directly to verify shapes, batching with `eqx.filter_jit` + `jax.vmap`,
and Matryoshka truncation without downloading weights:

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.multimodal.models as mxmm
from meristax.multimodal import EmbeddingGemma2Input

key = jr.PRNGKey(0)
model = mxmm.EmbeddingGemma2(
    text_config={
        "vocab_size": 64,
        "dim": 16,
        "embedding_dim": 16,
        "intermediate_size": 32,
        "depth": 2,
        "num_heads": 2,
        "sliding_num_kv_heads": 1,
        "sliding_head_dim": 8,
        "full_num_kv_heads": 1,
        "full_head_dim": 8,
        "sliding_window": 4,
        "ple_dim": 8,
        "mrl_dims": (4, 8, 16),
        "sliding_window_block_size": 4,
        "full_attention_chunk_size": 4,
    },
    vision_config={
        "dim": 16,
        "out_dim": 16,
        "depth": 1,
        "intermediate_size": 32,
        "num_heads": 2,
        "head_dim": 8,
        "patch_size": 2,
        "pooling_kernel_size": 3,
        "position_embedding_size": 16,
        "attention_chunk_size": 9,
    },
    audio_config={
        "num_mel_bins": 16,
        "subsampling_conv_channels": (4, 4),
        "dim": 16,
        "output_proj_dims": 16,
        "out_dim": 16,
        "depth": 1,
        "num_heads": 2,
        "ffn_mult": 2,
        "conv_kernel_size": 3,
        "attention_chunk_size": 4,
        "attention_context_left": 5,
        "attention_context_right": 0,
    },
    image_token_id=60,
    audio_token_id=61,
    video_token_id=62,
    key=key,
)

# One multimodal example: 2 image soft tokens (18 patches -> 2 after 3x3 pool) + 4 audio soft tokens (16 frames -> 4).
gx, gy = jnp.meshgrid(jnp.arange(6, dtype=jnp.int32), jnp.arange(3, dtype=jnp.int32), indexing="xy")
pos = jnp.stack([gx, gy], axis=-1).reshape(18, 2)
example = EmbeddingGemma2Input(
    input_ids=jnp.array([2, 60, 60, 61, 61, 61, 61, 1], dtype=jnp.int32),
    attention_mask=jnp.ones((8,), dtype=jnp.bool_),
    pixel_values=jr.randint(jr.PRNGKey(1), (1, 18, 12), 0, 256, dtype=jnp.uint8),
    image_position_ids=pos[None, :, :],
    audio_features=jr.normal(jr.PRNGKey(2), (1, 16, 16), dtype=jnp.float32),
    audio_mask=jnp.ones((1, 16), dtype=jnp.bool_),
)


@eqx.filter_jit
def embed_batch(m, batch, truncate_dim=None):
    return jax.vmap(lambda x: m(x, truncate_dim=truncate_dim, inference=True))(batch)


batch = jax.tree.map(lambda a: jnp.stack([a, a], axis=0), example)
full_emb = embed_batch(model, batch)  # (2, 16), unit-norm
short_emb = embed_batch(model, batch, truncate_dim=8)  # (2, 8), MRL-truncated before L2 norm
print(full_emb.shape, short_emb.shape)
assert jnp.allclose(jnp.linalg.norm(short_emb, axis=-1), 1.0, atol=1e-5)

# Post-hoc MRL truncation re-normalizes in float32.
post_mrl = mxmm.truncate_embeddings(full_emb, dim=4, allowed_dims=(4, 8, 16))
assert post_mrl.shape == (2, 4)
```

## Selective Modality Loading and Prompts

The current manifest does not yet include EmbeddingGemma 2. The examples using `pretrained=True` or the default
`EmbeddingGemma2Tokenizer()` require publication of the converted components and tokenizer. For local preprocessing,
pass `EmbeddingGemma2Tokenizer(path=...)` with the upstream `google/embeddinggemma-2` tokenizer JSON. The
[conversion script](../models/embeddinggemma2.py) pins the source revision and SHA-256 digests.

Once published, `mxmm.embeddinggemma2(pretrained=True, modalities=...)` downloads the requested component subfolders
from `RhizomeResearch/embeddinggemma-2` (native `bfloat16`, each subfolder `< 1 GiB`):

- `modalities=("text",)`: loads the text model (~517 MiB). The tokenizer loads `text/tokenizer.json` (30.7 MiB)
  separately.
- `modalities=("text", "vision")`: downloads `text/` and `vision/` (~837 MiB), supporting text, images, and visual-only
  video.
- `modalities=("text", "vision", "audio")` (default): downloads all three towers (~1.39 GiB).

Format retrieval queries and documents with `TASK_PROMPTS`, `format_query`, and `format_document`:

```python
from meristax.multimodal import TASK_PROMPTS, format_document, format_query

print(len(TASK_PROMPTS))  # 20 official task templates
q = format_query("Which planet has the largest moon?", task="Retrieval")
d = format_document("Ganymede orbits Jupiter and is larger than Mercury.", title="Solar System")
print(q)  # task: search result | query: Which planet has the largest moon?
print(d)  # title: Solar System | text: Ganymede orbits Jupiter and is larger than Mercury.
```

```python docs-test:network docs-test:requires=tokenizers
import jax
import jax.numpy as jnp

import meristax.multimodal.models as mxmm
from meristax.multimodal import EmbeddingGemma2Tokenizer, collate_inputs, prepare_input

# Text-only download (~517 MiB bfloat16); vision and audio are never fetched.
text_model = mxmm.embeddinggemma2(pretrained=True, modalities=("text",))
tokenizer = EmbeddingGemma2Tokenizer()

query_in = prepare_input(text="Which planet has the largest moon?", task="Retrieval", tokenizer=tokenizer)
doc_in = prepare_input(
    text="Ganymede orbits Jupiter and is larger than Mercury.",
    title="Solar System",
    tokenizer=tokenizer,
)
batch = collate_inputs([query_in, doc_in], text_pad_multiple=64)
jax_batch = jax.tree.map(jnp.asarray, batch)
embeddings = jax.vmap(lambda x: text_model(x, truncate_dim=256, inference=True))(jax_batch)
similarity = float(jnp.dot(embeddings[0].astype(jnp.float32), embeddings[1].astype(jnp.float32)))
print(embeddings.shape, embeddings.dtype, round(similarity, 4))
```

## Host Preprocessing and Loading Datasets

`meristax.multimodal` provides standalone JAX-free preprocessing helpers (`preprocess_image`, `load_audio_wav`,
`preprocess_audio`, `preprocess_video`, `prepare_input`, `collate_inputs`) designed to plug cleanly into local file
iterators, Hugging Face `datasets`, or external Grain / `xylax` pipelines.

- **Images (NaFlex):** `preprocess_image` preserves aspect ratios within one of five static soft-token budgets
  `(70, 140, 280, 560, 1120)` (default `280` for images, `140` per video frame) so XLA compiles at most 5 vision shapes
  regardless of input aspect ratio. Patches stay `uint8 [0, 255]` on the host to halve host-to-device transfer bandwidth
  and are rescaled on-device.
- **Audio:** `load_audio_wav` reads local uncompressed 16-bit PCM WAV files and resamples non-16 kHz audio via
  pure-NumPy Hann-sinc resampling (`allow_resample=True` by default; 16 kHz passes through bit-identically).
  `preprocess_audio` computes 128-bin HTK log-mel STFT frames padded to `audio_pad_multiple=128`. Pass
  `inputs.astype(jnp.bfloat16)` (or `dtype="bfloat16"` to `prepare_input`) to halve host-to-device audio bytes.
- **Video:** `preprocess_video` accepts pre-decoded RGB frames plus `timestamps_s` or `fps` and optional audio (sampling
  up to `max_frames=32` frames, adding `MM:SS` timestamps automatically when audio is provided). Decode
  `.mp4`/`.webm`/`.mp3`/`.flac` containers externally (for example with `ffmpeg`, `decord`, `torchcodec`, or `xylax`).

### Loading Local Multimodal Files (Images, PCM16 WAVs, Video Frame Folders)

This self-contained example writes local RGB images, a 44.1 kHz PCM16 WAV clip, and a two-frame video sequence into a
temporary directory, preprocesses them on the host, and collates a mixed-modality batch:

```python docs-test:requires=tokenizers,PIL
import json
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from meristax.multimodal import (
    EmbeddingGemma2Tokenizer,
    collate_inputs,
    load_audio_wav,
    prepare_input,
    preprocess_video,
)


def make_demo_tokenizer(path: Path) -> EmbeddingGemma2Tokenizer:
    # Minimal offline WordLevel tokenizer carrying EmbeddingGemma 2's special token IDs.
    specials = [
        (255999, "<|image>"),
        (256000, "<|audio>"),
        (258880, "<|image|>"),
        (258881, "<|audio|>"),
        (258882, "<image|>"),
        (258883, "<audio|>"),
        (258884, "<|video|>"),
    ]
    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "photo": 4, "clip": 5, **{t: i for i, t in specials}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>", special_tokens=[("<bos>", 2), ("<eos>", 1)]
    )
    payload = json.loads(tok.to_str())
    for tid, text in specials:
        payload["added_tokens"].append(
            {"id": tid, "content": text, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        )
    path.write_text(json.dumps(payload), encoding="utf-8")
    return EmbeddingGemma2Tokenizer(path=path)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    tok = make_demo_tokenizer(root / "tokenizer.json")

    # 1. Local image file
    img_path = root / "sample.png"
    Image.fromarray(np.full((96, 144, 3), 180, dtype=np.uint8)).save(img_path)

    # 2. Local 44.1 kHz 16-bit PCM WAV file (automatically resampled to 16 kHz)
    wav_path = root / "tone_44k.wav"
    t = np.arange(44_100, dtype=np.float32) / 44_100.0
    pcm = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(44_100)
        handle.writeframes(pcm.tobytes())

    # 3. Local pre-decoded video frames
    frames = [Image.open(img_path).convert("RGB"), Image.open(img_path).convert("RGB")]
    waveform_16k = load_audio_wav(wav_path)  # float32, 16 kHz mono

    ex_image = prepare_input(
        text="<|image|> photo", images=Image.open(img_path), image_max_soft_tokens=70, tokenizer=tok
    )
    ex_audio = prepare_input(text="<|audio|> clip", audio=wav_path, tokenizer=tok)
    ex_video = prepare_input(
        text="<|video|> clip",
        video=preprocess_video(frames, timestamps_s=[0.0, 1.0], audio=waveform_16k, max_soft_tokens=70),
        tokenizer=tok,
    )

    # Collate mixed modalities into one padded batch ready for jax.vmap (dummy slots are masked out).
    batch = collate_inputs([ex_image, ex_audio, ex_video], text_pad_multiple=64, audio_pad_multiple=128)
    print(batch.input_ids.shape, batch.pixel_values.shape, batch.audio_features.shape)
```

### Loading Datasets with Hugging Face `datasets`

Pair `datasets.load_dataset` (streaming or local Arrow shards) with `prepare_input` and `collate_inputs` across text
retrieval, image-caption, audio, and pre-decoded video datasets. Use explicit padding multiples (`text_pad_multiple=64`,
`audio_pad_multiple=128`) and fixed vision soft-token budgets so XLA reuses a small set of compiled executables across
batches:

```python docs-test:network docs-test:requires=datasets,tokenizers,PIL
import equinox as eqx
import jax
import jax.numpy as jnp
from datasets import Audio, load_dataset

import meristax.multimodal.models as mxmm
from meristax.multimodal import (
    EmbeddingGemma2Tokenizer,
    collate_inputs,
    prepare_input,
    preprocess_video,
)

tokenizer = EmbeddingGemma2Tokenizer()
eg2_model = mxmm.embeddinggemma2(pretrained=True)  # native bfloat16


@eqx.filter_jit
def encode_batch(m, batch):
    return jax.vmap(lambda x: m(x, truncate_dim=256, inference=True))(batch)


# 1. Text retrieval dataset (queries with task="Retrieval" + corpus documents with title=...)
query_ds = load_dataset("mteb/scifact", "queries", split="queries", streaming=True)
corpus_ds = load_dataset("mteb/scifact", "corpus", split="corpus", streaming=True)
query_examples = [
    prepare_input(text=row["text"], task="Retrieval", tokenizer=tokenizer)
    for row in query_ds.take(2)
]
doc_examples = [
    prepare_input(text=row["text"], title=row["title"] or None, tokenizer=tokenizer)
    for row in corpus_ds.take(2)
]
query_batch = jax.tree.map(jnp.asarray, collate_inputs(query_examples, text_pad_multiple=64))
doc_batch = jax.tree.map(jnp.asarray, collate_inputs(doc_examples, text_pad_multiple=64))
query_embeddings = encode_batch(eg2_model, query_batch)
doc_embeddings = encode_batch(eg2_model, doc_batch)

# 2. Image-caption dataset (streaming Parquet subset of Flickr8k image-caption pairs)
img_ds = load_dataset("jxie/flickr8k", split="train", streaming=True)
img_rows = list(img_ds.take(2))
img_examples = [
    prepare_input(
        text=f"<|image|> {row['caption_0']}",
        images=row["image"],
        image_max_soft_tokens=280,
        tokenizer=tokenizer,
    )
    for row in img_rows
]
img_batch = jax.tree.map(jnp.asarray, collate_inputs(img_examples, text_pad_multiple=64))
img_embeddings = encode_batch(eg2_model, img_batch)

# 3. Audio dataset (decode to 16 kHz mono float arrays via datasets.Audio)
aud_ds = (
    load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation", streaming=True)
    .cast_column("audio", Audio(sampling_rate=16_000))
)
aud_rows = list(aud_ds.take(2))
aud_examples = [
    prepare_input(
        text=f"<|audio|> {row['text']}",
        audio=row["audio"]["array"],
        audio_pad_multiple=128,
        tokenizer=tokenizer,
    )
    for row in aud_rows
]
# Cast audio features to bfloat16 on the host before transfer to halve PCIe bytes.
aud_batch = jax.tree.map(
    jnp.asarray,
    collate_inputs(aud_examples, text_pad_multiple=64, audio_pad_multiple=128).astype(jnp.bfloat16),
)
aud_embeddings = encode_batch(eg2_model, aud_batch)

# 4. Pre-decoded video frames + optional audio iteration (decode MP4/WebM externally via decord/PyAV/xylax)
decoded_video_clips = [
    {
        "frames": [img_rows[0]["image"].convert("RGB"), img_rows[0]["image"].convert("RGB")],
        "timestamps_s": [0.0, 1.0],
        "audio": None,  # visual-only clip
        "caption": "visual-only clip",
    },
    {
        "frames": [img_rows[1]["image"].convert("RGB"), img_rows[1]["image"].convert("RGB")],
        "timestamps_s": [0.0, 1.0],
        "audio": aud_rows[0]["audio"]["array"],  # optional 16 kHz mono soundtrack
        "caption": "audio-visual clip",
    },
]
vid_examples = [
    prepare_input(
        text=f"<|video|> {clip['caption']}",
        video=preprocess_video(
            clip["frames"],
            timestamps_s=clip["timestamps_s"],
            audio=clip["audio"],
            max_frames=32,
            max_soft_tokens=140,
            audio_pad_multiple=128,
        ),
        tokenizer=tokenizer,
    )
    for clip in decoded_video_clips
]
vid_batch = jax.tree.map(
    jnp.asarray,
    collate_inputs(vid_examples, text_pad_multiple=64, audio_pad_multiple=128).astype(jnp.bfloat16),
)
vid_embeddings = encode_batch(eg2_model, vid_batch)
print(query_embeddings.shape, doc_embeddings.shape, img_embeddings.shape, aud_embeddings.shape, vid_embeddings.shape)
```

### Sharing a Data Contract with `xylax` or Grain Workers

For large-scale training with sibling library `xylax` (or custom Grain worker pools), keep workers JAX-free by importing
only `meristax.multimodal` (never `meristax.multimodal.models` or `jax`) and verify preprocessing parity at worker
startup against `EmbeddingGemma2PreprocessingSpec.fingerprint()` (persisted in `text/config.json["input_spec"]`):

```python
import json

from meristax.multimodal import EmbeddingGemma2PreprocessingSpec

expected_spec = EmbeddingGemma2PreprocessingSpec()
# Round-trip the JSON payload stored in text/config.json["input_spec"] and verify exact parity:
checkpoint_input_spec = json.loads(json.dumps(expected_spec.to_dict()))
loaded_spec = EmbeddingGemma2PreprocessingSpec(
    **{
        **checkpoint_input_spec,
        "supported_soft_tokens": tuple(checkpoint_input_spec["supported_soft_tokens"]),
    }
)
assert loaded_spec.fingerprint() == expected_spec.fingerprint()
print(expected_spec.supported_soft_tokens)  # (70, 140, 280, 560, 1120)
print(expected_spec.fingerprint())  # sha256:... (prompt-independent parity contract for xylax/Grain)
```

Inside each JAX-free Grain / `xylax` host worker process, validate `input_spec` once on initialization, prepare raw
records across all modalities (text queries/documents, images, audio waveforms, and pre-decoded video frames with
optional audio), and yield padded NumPy `EmbeddingGemma2Input` batches for host-to-device transfer:

```python docs-test:requires=tokenizers,PIL
import tempfile
from pathlib import Path

import numpy as np

from meristax.multimodal import (
    EmbeddingGemma2Input,
    EmbeddingGemma2PreprocessingSpec,
    collate_inputs,
    prepare_input,
    preprocess_video,
)


class EmbeddingGemma2HostWorker:
    """JAX-free host transform for xylax / Grain worker processes."""

    def __init__(self, checkpoint_input_spec: dict, *, tokenizer=None):
        local_spec = EmbeddingGemma2PreprocessingSpec()
        remote_spec = EmbeddingGemma2PreprocessingSpec(
            **{
                **checkpoint_input_spec,
                "supported_soft_tokens": tuple(checkpoint_input_spec["supported_soft_tokens"]),
            }
        )
        if remote_spec.fingerprint() != local_spec.fingerprint():
            raise ValueError("Worker preprocessing spec does not match checkpoint input_spec.")
        self.tokenizer = tokenizer

    def prepare_record(self, record: dict) -> EmbeddingGemma2Input:
        video = record.get("video")
        if isinstance(video, dict):
            video = preprocess_video(
                video["frames"],
                timestamps_s=video.get("timestamps_s"),
                fps=video.get("fps"),
                audio=video.get("audio"),
                max_frames=32,
                max_soft_tokens=video.get("max_soft_tokens", 140),
            )
        return prepare_input(
            text=record.get("text"),
            images=record.get("images"),
            video=video,
            audio=record.get("audio"),
            task=record.get("task"),
            title=record.get("title"),
            image_max_soft_tokens=record.get("image_max_soft_tokens", 280),
            tokenizer=self.tokenizer,
        )

    def collate_records(self, records: list[dict]) -> EmbeddingGemma2Input:
        prepared = [self.prepare_record(rec) for rec in records]
        return collate_inputs(prepared, text_pad_multiple=64, audio_pad_multiple=128)


with tempfile.TemporaryDirectory() as worker_tmp:
    worker_tok = make_demo_tokenizer(Path(worker_tmp) / "tokenizer.json")
    worker = EmbeddingGemma2HostWorker(
        EmbeddingGemma2PreprocessingSpec().to_dict(),
        tokenizer=worker_tok,
    )
    rgb = np.full((48, 48, 3), 128, dtype=np.uint8)
    wav_16k = np.zeros(16_000, dtype=np.float32)

    records = [
        {"text": "photo", "task": "Retrieval"},
        {"text": "photo", "title": "clip"},
        {"text": "<|image|> photo", "images": rgb, "image_max_soft_tokens": 70},
        {"text": "<|audio|> clip", "audio": wav_16k},
        {
            "text": "<|video|> clip",
            "video": {"frames": [rgb, rgb], "timestamps_s": [0.0, 1.0], "audio": wav_16k, "max_soft_tokens": 70},
        },
    ]
    worker_batch = worker.collate_records(records)
    assert worker_batch.input_ids.shape[0] == 5 and worker_batch.input_ids.shape[1] % 64 == 0
    assert worker_batch.pixel_values.shape == (5, 1, 70 * 9, 768)
    assert worker_batch.video_pixel_values.shape == (5, 2, 70 * 9, 768)
    assert worker_batch.audio_features.shape == (5, 1, 128, 128)
```

## Multi-Tower Fine-Tuning (`mxft`) and Weight Quantization (`mxq`)

`EmbeddingGemma2` tags its towers (`multimodal.text`, `multimodal.vision`, `multimodal.audio`) and inner projectors
(`multimodal.projector`) so `meristax.finetune` scopes LLRD depths, uniform-LR PEFT groups, and partial unfreezing
independently per tower:

```python
import lignax

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.serialization import from_pretrained, save_model

# 1. Per-tower LLRD: text, vision, and audio blocks/projectors receive independent depth schedules.
llrd_plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="full"),
    labels=mxft.LLRDConfig(decay=0.8),
)
print(sorted(k for k in llrd_plan.group_specs if "projector" in k or "block_00" in k)[:6])

# 2. Tower-scoped LoRA (e.g. adapt vision + text attention projections with uniform LR).
lora_model = mxft.apply_lora(
    model,
    mxft.LoRAConfig(
        rank=2,
        alpha=4.0,
        target=mxft.TargetSpec(tags_any=("attention.q", "attention.proj")),
    ),
    key=jr.PRNGKey(10),
)
lora_plan = mxft.prepare_finetune(
    lora_model,
    trainable=mxft.TrainableSpec(mode="peft"),
    labels=mxft.LLRDConfig.uniform(),
)
assert "lora_A_text_decay" in lora_plan.group_specs
assert "lora_A_vision_decay" in lora_plan.group_specs
assert "lora_B_audio_decay" in lora_plan.group_specs

# 3. Linear probe keeps embedding_projection intact; token-level FeatureSpec supports dotted mask_field + mask_polarity.
probe = mxft.make_linear_probe(model, in_features=16, out_features=5, key=jr.PRNGKey(11))
assert probe(example, inference=True).shape == (5,)

token_spec = mxft.FeatureSpec(
    endpoint="features",
    output_layout="BTC",
    token_selection="all",
    pooling="mean_token",
    mask_field="inputs.attention_mask",
    mask_polarity="valid",
)
pooled_tokens = mxft.extract_features(model, example, feature_spec=token_spec, inference=True)
assert pooled_tokens.shape == (16,)

# 4. Weight quantization with rematerialized forward resolution and single-directory checkpoint round-trip.
q_plan = mxq.weight_plan(
    model,
    lignax.presets.w8_per_channel,
    target=mxft.TargetSpec(tags_any=("multimodal.text", "multimodal.audio")),
    min_in_features=4,
)
q_model = lignax.convert(lignax.prepare(model, q_plan))
q_out = mxq.call_resolved(q_model, lambda m: m(example, inference=True), checkpoint=True)
assert q_out.shape == (16,)

save_model("eg2_quantized", q_model, q_model.model_config)
reloaded = from_pretrained("eg2_quantized")
assert mxq.call_resolved(reloaded, lambda m: m(example, inference=True)).shape == (16,)
```

## Vision cuDNN Attention and Modular ONNX Export

On NVIDIA GPUs with `bfloat16` weights, `with_attention_implementation(model, "cudnn")` accelerates the 16-layer
`head_dim = 64` vision tower via cuDNN sequence-length masks while leaving the wide-head text backbone
(`head_dim = 256/512`) and USM Conformer audio tower on `"xla"`:

```python
from meristax.core.layers import with_attention_implementation

cudnn_model = with_attention_implementation(model, "cudnn")
assert all(b.attn.implementation == "cudnn" for b in cudnn_model.vision_tower.blocks)
```

For ONNX Runtime deployment, switch back to `"xla"` in `float32` and export the modular seams (`encode_vision`,
`encode_audio`, and `encode_with_embeds`, or `encode_text` for text-only) so every `.onnx` graph stays under protobuf's
2 GiB limit; see [Exporting EmbeddingGemma 2 to ONNX](export.md#export-embeddinggemma-2-modularly) and
`models/export_embeddinggemma2_onnx.py`.
