# Calibration Data

Calibration measures what the layers of a model receive on representative examples. For weight fitting, start with
unlabeled inputs. Task-aware sensitivity and evaluation may also need targets.

The [quantization guide](quantization.md) shows how to choose a method. In `meristax.quantize` (`mxq`), use the same
`fn` and `batches` convention for `quantize_ptq`, `quantize_weights`, `calibrate_activations`, `collect_input_stats`,
`migrate_scales`, `score_sensitivity`, `reconstruct_blocks` and `apply_cloq`. Weight-only RTN and MSE and dynamic
activation ranges can run without data. The [calibration collectors](finetuning/calibration-collectors.md) in
`meristax.finetune` serve EVA initialization and model merging.

For [fitted ranking and checkpoint comparisons](quantization.md#compare-reloaded-checkpoints), wrap the inputs of each
batch in `mxq.PTQBatch(ids, inputs, targets)`. Supply a replayable sequence and one stable, unique string ID per
independent example. Keep the data and IDs disjoint across splits.

## Which Examples, and How Many

- **Use inputs like those the model will get,** with the same preprocessing. A model for photos needs photos, and a
  search model needs queries as well as documents.
- **Start with 128 examples.** Most [measurements](quantization.md#measured-results) in the quantization guide use that
  many. What counts for GPTQ is the number of input vectors, and each token or patch gives one. An image of 224 x 224
  pixels gives a ViT-S/14 at least 256 vectors, so 128 images give over 32,000 vectors for layers with 384 to 1536
  inputs. `report.weight_ptq.leaves[path].sample_to_dim_ratio` is this ratio for one weight. Below 1, use more data.
- **Shuffle first.** Many files are sorted by class, speaker or date, so the first 128 rows may all be alike.
- **Keep test data out.** Take calibration examples from the training set. Remove duplicates before you split a dataset,
  or the same example ends up on both sides.

## The Form of a Batch

You pass a function `fn` and the `batches` for it. `fn(model, ...)` runs the model on one batch, so it usually contains
the `jax.vmap`:

```python
import hashlib
from collections.abc import Callable, Iterator

import equinox as eqx
import jax
import jax.random as jr
import lignax
import numpy as np

import meristax.language.models as mxlm
import meristax.quantize as mxq
import meristax.vision.models as mxvm


@eqx.filter_jit
def forward(model, *inputs):
    return jax.vmap(lambda *example: model(*example, inference=True))(*inputs)


vit = mxvm.VisionTransformer(
    img_size=28,
    in_channels=1,
    dim=64,
    patch_size=7,
    num_heads=[4],
    depths=[2],
    num_classes=10,
    key=jr.key(0),
)
images = np.random.default_rng(0).normal(size=(32, 1, 28, 28)).astype(np.float32)
batches = [(images[i : i + 8],) for i in range(0, 32, 8)]  # 4 batches of one argument

w4 = lignax.presets.w4_per_channel
q_vit, report = mxq.quantize_ptq(vit, forward, batches, weights=w4)
assert report.weight_ptq.leaves["blocks.0.blocks.0.mlp.fc1.weight"].sample_to_dim_ratio > 1
```

The type of a batch decides how `fn` is called. Only a plain `tuple` is unpacked:

| Element of `batches`                           | Call                      |
| ---------------------------------------------- | ------------------------- |
| `(images,)`                                    | `fn(model, images)`       |
| `(ids, padding)`                               | `fn(model, ids, padding)` |
| `images`, an array                             | `fn(model, images)`       |
| a `NamedTuple`, such as `EmbeddingGemma2Input` | `fn(model, batch)`        |
| `[images]`, a `list`                           | `fn(model, [images])`     |

The last row is rarely what you want, so write a tuple.

- **Use a list or repeatable loader.** A function that returns a fresh iterator each time saves input memory. Replay the
  same examples, masks and order on every pass. A generator object works only for one pass, as in
  `calibrate_activations` without `device=`. Block streaming and several statistics windows need replay.
- **Start with a representative batch.** Include all target layers and modalities. `quantize_ptq` checks coverage on the
  first batch and can report weights `not in the first batch`. Operation counts also come from this sample.
- **Limit the number of shapes.** Use a few sequence lengths to reduce recompilation. A shorter last batch can work.
  Keep dropout off with a static `inference=True` inside `fn`.

### When routing varies

Different shapes or static arguments can change which projections share inputs or which layers can safely exchange a
scale. With a list or tuple of batches, Meristax checks the supplied signatures up front, splits groups when necessary
and skips unsafe transfers (`batch_dependent_bridge`). With loaders, it checks new signatures as they arrive. If a
loader fails with a routing error, use a consistent forward path or pass `list(read_batches())` when it fits in memory.
Include all deployment routes before moving scales and test them on the migrated model.

For several JAX processes, give each host distinct examples with the same number of batches and matching routing.
Statistics merge across hosts. See [large models](quantization.md#large-models) for memory limits and sharding.

### Padding

The text encoders, EmbeddingGemma 2 towers and T0 use their existing token or patch masks to exclude padding from
projection statistics and activation ranges at supported sites. A real zero row still counts. A convolution patch counts
only when all in-bounds positions are valid. Causal visibility alone cannot identify padding. Check `valid_mask_active`
and `sample_count` together with `excluded_rows` for input statistics or `excluded_elements` for activation sites. A
supplied all-true mask is active with zero exclusions. Paired input statistics require the two paths to agree on which
vectors are valid. Supply enough valid examples for every scale. A valid NaN or infinity is an error. If second moments
overflow FP32 despite finite inputs, check input units, preprocessing and extreme values.

Block reconstruction checks the validity supplied at each block boundary separately. Pass `valid_mask` as a boolean
keyword argument with a singleton channel axis, for example `valid[:, None]` for token vectors. The block must preserve
this geometry. The text and vision towers of EmbeddingGemma 2 provide their own token masks. Check `valid_mask_active`,
`observed_elements` and `excluded_elements` in each block report. Without a block mask all positions count. Trim padding
or use equal valid lengths when a block cannot provide a reliable mask. For Fisher weighting, also mask the task loss
and keep the forward and backward computations finite on real tokens. Reconstruction and asymmetric GPTQ feed both sides
of a block comparison from the same raw batch. Separate stacks and fitting stages can still read your loader again. Keep
order, values and valid positions stable.

AST receives a fixed spectrogram and TabPFN's train/test boundary does not indicate padding. For these models and custom
layers without validity information, use unpadded examples or bucket similar lengths. A warning about zero vectors
cannot detect nonzero padding. Record the mask convention, preprocessing, data revision, sampled order and attention
backend with `report.to_provenance_dict(context=...)`.

### Record the inputs used

A comparison's ID digest can stay the same after a preprocessing or mask change. To catch either, hash batches in the
order consumed and include every validity mask. For pairs of numeric **host arrays**, this example needs at most a
contiguous copy of one array at a time. It records batch boundaries, shapes and dtypes as well as values.

```python
def input_digest(batches):
    digest = hashlib.sha256()
    for inputs, valid in batches:
        for array in (inputs, valid):
            value = np.ascontiguousarray(array)
            if value.dtype.hasobject:
                raise TypeError("Hash numeric arrays and boolean masks only.")
            header = (value.shape, value.dtype.str, value.dtype.name)
            digest.update(repr(header).encode("ascii") + b"\0")
            digest.update(value.view(np.uint8))
    return digest.hexdigest()


rows = np.arange(12, dtype=np.float32).reshape(3, 4)
mask = np.array([True, True, False])
fingerprint = input_digest([(rows, mask)])
assert fingerprint != input_digest([(rows, mask[::-1])])
```

Record the result with your calibration revision, sampled IDs, preprocessing and mask convention in
`compare_ptq(..., provenance=...)` or the report context. Include additional input fields and targets in a fixed order
if they affect the result. Keep the model digest separate. Compute a holdout digest only when that split opens. With a
streaming source, update the digest during a real pass and compare later passes against it.

### Replay identical calibration batches

Build the selection once and return a callable that replays those indices. Each pass must see the same inputs in the
same order. Check the selection before quantization.

```python
def calibration_batches(
    prepare: Callable[..., tuple],
    *arrays: np.ndarray,
    num_examples: int = 128,
    batch_size: int = 16,
    seed: int = 0,
) -> Callable[[], Iterator[tuple]]:
    """Return a function that yields the same random batches each time it is called.

    ``prepare`` gets the selected rows of each array, and returns the arguments of the
    model call as a tuple.
    """
    if num_examples % batch_size:
        raise ValueError("num_examples must be a multiple of batch_size.")
    order = np.random.default_rng(seed).permutation(len(arrays[0]))[:num_examples]

    def read() -> Iterator[tuple]:
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            yield prepare(*(array[rows] for array in arrays))

    return read


read_batches = calibration_batches(lambda x: (x,), images, num_examples=32, batch_size=8)
first, second = list(read_batches()), list(read_batches())
assert len(first) == len(second) == 4
for (a,), (b,) in zip(first, second, strict=True):
    np.testing.assert_array_equal(a, b)
q_vit, _ = mxq.quantize_ptq(vit, forward, read_batches, weights=w4)
```

## Datasets on This Page

The examples below use small local fixtures. To run against public datasets, see the
[download and qualification scripts](../dev/qualification/calibration.md). These verify file digests where available and
return NumPy arrays or Python lists. Check each dataset's terms before use.

| Dataset                                                                                                                  | Holds                                         | Licence                                                                                                                                             | Download                   |
| ------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)                                                        | 70,000 grey images of clothes, 28 x 28 pixels | MIT                                                                                                                                                 | 31 MB                      |
| [Flickr8k](https://huggingface.co/datasets/jxie/flickr8k)                                                                | 8,000 photos with 5 captions each             | None stated on the card. The photos belong to their Flickr authors, and the original release was for non-commercial research and education.         | about 14 MB per 100 photos |
| [SciFact](https://huggingface.co/datasets/mteb/scifact)                                                                  | 5,183 abstracts and 1,109 claims              | "Unknown" on the card. The [original project](https://github.com/allenai/scifact) states CC BY 4.0 for the claims and ODC-By 1.0 for the abstracts. | 8 MB                       |
| [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)                                       | 5,574 text messages, 13% spam                 | CC BY 4.0                                                                                                                                           | 0.2 MB                     |
| [LibriSpeech extract](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy)                         | 73 English utterances of one speaker          | CC BY 4.0 for LibriSpeech                                                                                                                           | 9 MB                       |
| [Spoken Arabic Digit](https://archive.ics.uci.edu/dataset/195/spoken+arabic+digit)                                       | 8,800 spoken digits as MFCC features          | CC BY 4.0                                                                                                                                           | 15 MB                      |
| [Human Activity Recognition (HAR)](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | 10,299 windows of smartphone sensor data      | CC BY 4.0 on the UCI page, but the README in the archive says "Any commercial use is prohibited".                                                   | 61 MB                      |

The loaders for the Hugging Face Hub need `pip install datasets`. A short script that stops reading a streamed dataset
early may abort at exit with code 134, after its work is done. This was seen with `datasets` 5.2.0 and `pyarrow` 26.0.1,
and does not come from Meristax.

## Images

### Fashion-MNIST from its files

```python
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def grey_input(images: np.ndarray) -> tuple[np.ndarray]:
    """``(B, 1, 28, 28)`` in [-1, 1], for a model trained on grey images."""
    return (images[:, None].astype(np.float32) / 127.5 - 1.0,)


def imagenet_input(images: np.ndarray) -> tuple[np.ndarray]:
    """``(B, 3, 224, 224)`` with ImageNet statistics, for DINOv2 and other pretrained ViTs."""
    large = images.repeat(8, axis=1).repeat(8, axis=2)[:, None].astype(np.float32) / 255
    return ((large - IMAGENET_MEAN) / IMAGENET_STD,)


frames = np.zeros((2, 28, 28), dtype=np.uint8)
frames[1] = 255
(grey,) = grey_input(frames)
(rgb,) = imagenet_input(frames)
assert grey.shape == (2, 1, 28, 28) and rgb.shape == (2, 3, 224, 224)
np.testing.assert_array_equal(grey[:, 0, 0, 0], [-1, 1])
restored = rgb * IMAGENET_STD + IMAGENET_MEAN
np.testing.assert_allclose(restored[:, :, ::8, ::8], np.repeat(frames[:, None] / 255, 3, axis=1), atol=1e-6)
```

`grey_input` suits the small model above. A pretrained ViT needs larger images with three channels.

Apply the same square crop and channel statistics used in deployment. Keep training images for calibration and reserve a
disjoint split for evaluation.

### Fashion-MNIST streamed from the Hub

With `streaming=True`, `datasets` downloads only what it reads. Construct the stream inside the batch factory, set its
selection seed, and cap record count before batching. Check that the selected IDs match on every pass.

### Photos

For a folder of image files, read each file with `meristax.vision.io.load_image` (see [Vision](vision.md)). For
Flickr8k, keep one caption per image for [paired calibration](#images-with-text).

Center-crop the shortest side, resize to the checkpoint resolution and normalize each channel. Group 128 examples into
batches of 16 for a small first comparison.

## Text

### SciFact for a search model

SciFact holds claims (the queries) and abstracts (the documents). EmbeddingGemma 2 reads the two with different prompts,
so calibrate on both. All inputs get the same length, and each function then compiles once.

Select claims and corresponding abstracts separately. Retain the query and document IDs with the relevance labels for
later ranking evaluation.

### SMS Spam for a model of your own

A model with two inputs takes batches with two arrays. Here they are byte values as token ids, and a padding mask. Many
messages are shorter than 96 bytes. The encoder passes [padding](#padding) information to projection observers.

```python
def byte_tokens(texts: list[str], length: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Return UTF-8 byte ids and a padding mask, both ``(N, length)``; 1 marks padding."""
    ids = np.zeros((len(texts), length), np.int32)
    padding = np.ones((len(texts), length), np.int32)
    for row, text in enumerate(texts):
        data = np.frombuffer(text.encode("utf-8")[:length], np.uint8)
        ids[row, : len(data)], padding[row, : len(data)] = data, 0
    return ids, padding


encoder = mxlm.TextTransformerEncoder(
    dim=64, mlp_ratio=2.0, depth=2, num_heads=4, vocab_size=256, key=jr.key(1)
)
ids, padding = byte_tokens(["See you at noon", "Claim your free prize now"], length=32)
assert forward(encoder, ids, padding).shape == (2, 64)
```

Run `byte_tokens` on the calibration texts and group the IDs and padding as a tuple before collecting activations.

## Audio

### LibriSpeech extract for the Audio Spectrogram Transformer

The pretrained AST reads log-mel frames, which `preprocess_ast_waveform` computes from a waveform
([audio preprocessing](../concepts/audio-preprocessing.md)). All clips of this extract are from one speaker, so it shows
the calls but is too narrow to calibrate a model for real use. For that, take recordings from your application. For WAV
files, such as those of Speech Commands, `load_ast_wav(path, spec=ast_spec)` also reads the file.

Since version 4, `datasets` decodes audio with `torchcodec`, which needs PyTorch and FFmpeg. With `decode=False`, it
leaves the bytes to another decoder, here `soundfile` (`pip install soundfile`).

Decode the waveform and its original sample rate, then pass both to `preprocess_ast_waveform` with the
checkpoint-specific spec. Keep the utterance ID alongside its batch.

### Spoken Arabic Digit for a model of your own

This set holds no audio, only 13 MFCCs (a compact description of the spectrum) per frame. No published model reads them.
Utterances have 4 to 93 frames, so 96 frames keep all of them whole:

```python
recordings = [np.ones((4, 13), np.float32), np.full((12, 13), 2, np.float32)]
features = np.zeros((len(recordings), 96, 16), dtype=np.float32)
valid = np.zeros((len(recordings), 96), dtype=bool)
for row, values in enumerate(recordings):
    features[row, :len(values), :13] = values
    valid[row, :len(values)] = True
assert np.all(features[~valid] == 0)
np.testing.assert_allclose(features[valid][:, :13].mean(axis=0), (4 + 12 * 2) / 16)
```

Exclude padded frames from the feature statistics. Fit mean and standard deviation on training MFCCs alone. Reuse them
without refitting on evaluation records.

## Images with Text

Use paired photos and captions from Flickr8k and the tokenizer matching the text tower. In EmbeddingGemma 2, a photo
passes through the vision tower and the text tower, and a caption only through the text tower. So the photos come first.

Create image and caption inputs independently. Collate each tower’s inputs with consistent padding and maintain the
original pair IDs across towers.

## Time Series and Tables

Both examples use the HAR dataset. It has the raw acceleration of each window, and 561 features computed from it. The
people in the test set do not occur in the training set.

```python
signals = np.arange(2 * 3 * 128, dtype=np.float32).reshape(2, 3, 128)
history, target = signals[..., :96], signals[..., 96:]
assert history.shape == (2, 3, 96) and target.shape == (2, 3, 32)
np.testing.assert_array_equal(history[..., -1] + 1, target[..., 0])
```

### Time series: T0

`T0.predict` takes a whole batch and scales the raw values itself, so `fn` needs no `jax.vmap`.

Group histories by sequence length, reserve the prediction horizon and pass the batch directly to `predict`.

### Tables: TabPFN

TabPFN reads a whole table at once: rows with known labels, then rows to classify. So one batch is one table, and 8
tables with 384 rows each are enough to start with.

For each independently sampled task, keep the first 256 rows labeled and reserve the remaining 128 as queries. Only pass
known labels to the model.

## Next Steps

Compare the quantized model with the floating-point model on held-out data, with the metric of your task. The
[quantization guide](quantization.md#measured-results) shows what to expect for these models, and how to choose a
method.
