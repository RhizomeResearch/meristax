# multimodal qualification

These supplemental checks use the setup in the [guide](../../how-to/multimodal.md). Run live examples with the opt-in
test documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Selective Modality Loading and Prompts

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

## Loading Datasets with Hugging Face `datasets`

```python docs-test:network docs-test:requires=datasets,tokenizers,PIL,soundfile
import io

import equinox as eqx
import jax
import jax.numpy as jnp
import soundfile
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

# 3. Audio dataset. `datasets` 4 and later decode audio with `torchcodec`, which needs PyTorch and FFmpeg.
# With `decode=False`, `soundfile` can decode the bytes instead. These clips are 16 kHz mono.
aud_ds = (
    load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation", streaming=True)
    .cast_column("audio", Audio(decode=False))
)
aud_rows = list(aud_ds.take(2))
waveforms = []
for row in aud_rows:
    waveform, sampling_rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    assert sampling_rate == 16_000
    waveforms.append(waveform)
aud_examples = [
    prepare_input(
        text=f"<|audio|> {row['text']}",
        audio=waveform,
        audio_pad_multiple=128,
        tokenizer=tokenizer,
    )
    for row, waveform in zip(aud_rows, waveforms)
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
        "audio": waveforms[0],  # optional 16 kHz mono soundtrack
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
