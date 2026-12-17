# Calibration Data

Calibration measures what the layers of a model receive on representative examples. For weight fitting, start with
unlabeled inputs. Task-aware sensitivity and evaluation may also need targets.

The [quantization guide](quantization.md) shows how to choose a method. In `meristax.quantize` (`mxq`), use the same
`fn` and `batches` convention for `quantize_ptq`, `quantize_weights`, `calibrate_activations`, `collect_input_stats`,
`migrate_scales`, `score_sensitivity`, `reconstruct_blocks` and `apply_cloq`. Weight-only RTN and MSE and dynamic
activation ranges can run without data. The [calibration collectors](finetuning/calibration_collectors.md) in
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
import functools
import gzip
import hashlib
import io
import itertools
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path

import equinox as eqx
import jax
import jax.random as jr
import lignax
import numpy as np

import meristax.audio.models as mxam
import meristax.language.models as mxlm
import meristax.multimodal.models as mxmm
import meristax.quantize as mxq
import meristax.tabular.models as mxtm
import meristax.timeseries.models as mxtsm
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

### Two helpers for all loaders

The loaders below share two functions. `fetch` downloads a file once and checks its content. `calibration_batches` draws
random examples, and returns a function, so that every pass reads the same batches again:

```python
def fetch(url: str, sha256: str, folder: str | Path = "data") -> Path:
    """Download *url* into *folder* once, and check its content on every call."""
    path = Path(folder) / urllib.parse.unquote_plus(url.rsplit("/", 1)[-1])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(f"{path} has SHA-256 {digest}, expected {sha256}.")
    return path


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
q_vit, _ = mxq.quantize_ptq(vit, forward, read_batches, weights=w4)
```

## Datasets on This Page

The loaders return NumPy arrays or Python lists, and those with labels also serve for training. Read the terms of a
dataset before you use it for more than an experiment.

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
FASHION_MNIST_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FASHION_MNIST_SHA256 = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def load_fashion_mnist(split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """Return uint8 images ``(N, 28, 28)`` and labels ``(N,)``; *split* is train or t10k."""

    def read(kind: str, header_bytes: int) -> np.ndarray:
        name = f"{split}-{kind}-ubyte.gz"
        path = fetch(FASHION_MNIST_URL + name, FASHION_MNIST_SHA256[name])
        with gzip.open(path) as file:
            return np.frombuffer(file.read(), np.uint8, offset=header_bytes)

    return read("images-idx3", 16).reshape(-1, 28, 28), read("labels-idx1", 8)


def grey_input(images: np.ndarray) -> tuple[np.ndarray]:
    """``(B, 1, 28, 28)`` in [-1, 1], for a model trained on grey images."""
    return (images[:, None].astype(np.float32) / 127.5 - 1.0,)


def imagenet_input(images: np.ndarray) -> tuple[np.ndarray]:
    """``(B, 3, 224, 224)`` with ImageNet statistics, for DINOv2 and other pretrained ViTs."""
    large = images.repeat(8, axis=1).repeat(8, axis=2)[:, None].astype(np.float32) / 255
    return ((large - IMAGENET_MEAN) / IMAGENET_STD,)
```

`grey_input` suits the small model above. A pretrained ViT needs larger images with three channels:

```python docs-test:network
train_images, train_labels = load_fashion_mnist("train")
q_vit, _ = mxq.quantize_ptq(vit, forward, calibration_batches(grey_input, train_images), weights=w4)

# 224 x 224 pixels instead of the 518 x 518 of the checkpoint.
dinov2 = mxvm.dinov2_vits14_reg(pretrained=True, dynamic_img_size=True)
q_dinov2, report = mxq.quantize_ptq(
    dinov2, forward, calibration_batches(imagenet_input, train_images), weights=w4
)
print(report.summary())
```

### Fashion-MNIST streamed from the Hub

With `streaming=True`, `datasets` downloads only what it reads. `stream_batches` is a function, not an iterator, so each
pass streams the same batches again:

```python docs-test:network docs-test:requires=datasets,PIL
from datasets import load_dataset


def fashion_mnist_stream(
    num_batches: int = 8, batch_size: int = 16, seed: int = 0
) -> Iterator[tuple[np.ndarray]]:
    """Yield ``(B, 1, 28, 28)`` batches in [-1, 1]."""
    rows = load_dataset("zalando-datasets/fashion_mnist", split="train", streaming=True)
    # A stream is shuffled within a buffer, which is downloaded first.
    rows = rows.shuffle(seed=seed, buffer_size=1_000)
    for batch in rows.batch(batch_size).take(num_batches):
        yield grey_input(np.stack([np.asarray(image) for image in batch["image"]]))


stream_batches = functools.partial(fashion_mnist_stream, num_batches=4)
q_vit, _ = mxq.quantize_ptq(vit, forward, stream_batches, weights=w4)
```

### Photos

For a folder of image files, read each file with `meristax.vision.io.load_image` (see [Vision](vision.md)). This loader
takes photos from Flickr8k instead, with one caption each for the [image-text example](#images-with-text):

```python docs-test:network docs-test:requires=datasets,PIL
from PIL import Image


def load_flickr8k(count: int, split: str = "validation") -> list[tuple[Image.Image, str]]:
    """Return the first *count* photos of *split* with their first caption.

    Neighbouring rows are unrelated photos, so the first ones are a fair sample.
    """
    rows = load_dataset("jxie/flickr8k", split=split, streaming=True)
    return [(row["image"].convert("RGB"), row["caption_0"]) for row in rows.take(count)]


def imagenet_crop(image: Image.Image, size: int = 224) -> np.ndarray:
    """Return the centre crop ``(3, size, size)`` with ImageNet statistics."""
    scale = size * 256 / 224 / min(image.size)
    image = image.resize([round(side * scale) for side in image.size], Image.Resampling.BICUBIC)
    left, top = (image.width - size) // 2, (image.height - size) // 2
    crop = np.asarray(image.crop((left, top, left + size, top + size)), np.float32) / 255
    return (crop.transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD


pairs = load_flickr8k(128)
photos = np.stack([imagenet_crop(image) for image, _ in pairs])
photo_batches = [(photos[i : i + 16],) for i in range(0, len(photos), 16)]
q_dinov2, _ = mxq.quantize_ptq(dinov2, forward, photo_batches, weights=w4)
```

## Text

### SciFact for a search model

SciFact holds claims (the queries) and abstracts (the documents). EmbeddingGemma 2 reads the two with different prompts,
so calibrate on both. All inputs get the same length, and each function then compiles once:

```python docs-test:network docs-test:requires=datasets,tokenizers
from datasets import load_dataset

from meristax.multimodal import EmbeddingGemma2Tokenizer, collate_inputs, prepare_input


def load_scifact() -> tuple[dict[str, dict], dict[str, str], dict[str, set[str]]]:
    """Return documents and queries by id, and the relevant documents of each test query."""
    corpus = load_dataset("mteb/scifact", "corpus", split="corpus")
    queries = load_dataset("mteb/scifact", "queries", split="queries")
    relevant: dict[str, set[str]] = {}
    for row in load_dataset("mteb/scifact", "default", split="test"):
        relevant.setdefault(row["query-id"], set()).add(row["corpus-id"])
    return (
        {row["_id"]: {"title": row["title"], "text": row["text"]} for row in corpus},
        {row["_id"]: row["text"] for row in queries},
        relevant,
    )


tokenizer = EmbeddingGemma2Tokenizer()


def tokenize(text: str, length: int = 256, **kind):
    example = prepare_input(text=text, tokenizer=tokenizer, **kind)
    return example._replace(
        input_ids=example.input_ids[:length], attention_mask=example.attention_mask[:length]
    )


documents, queries, relevant = load_scifact()
rng = np.random.default_rng(0)
# Queries of the test set stay out.
some_queries = rng.choice([i for i in queries if i not in relevant], 32, replace=False)
some_documents = rng.choice(list(documents), 96, replace=False)
examples = [tokenize(queries[i], task="Retrieval") for i in some_queries]
examples += [tokenize(documents[i]["text"], title=documents[i]["title"]) for i in some_documents]
text_batches = [
    collate_inputs(examples[i : i + 16], text_pad_multiple=256) for i in range(0, 128, 16)
]

# Each batch is a NamedTuple, so `forward` gets it as one argument.
text_model = mxmm.embeddinggemma2(pretrained=True, modalities=("text",))
q_text_model, report = mxq.quantize_ptq(text_model, forward, text_batches, weights=w4)
```

### SMS Spam for a model of your own

A model with two inputs takes batches with two arrays. Here they are byte values as token ids, and a padding mask. Many
messages are shorter than 96 bytes. The encoder passes [padding](#padding) information to projection observers.

```python
SMS_SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SMS_SPAM_SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"


def load_sms_spam() -> tuple[list[str], np.ndarray]:
    """Return the 5,171 distinct messages and their labels, where 1 is spam.

    Duplicates are dropped, since they would leak from a calibration set into a test set.
    """
    with zipfile.ZipFile(fetch(SMS_SPAM_URL, SMS_SPAM_SHA256)) as archive:
        lines = archive.read("SMSSpamCollection").decode("utf-8").splitlines()
    label_of = {text: label for label, text in (line.split("\t", 1) for line in lines)}
    return list(label_of), np.array([label == "spam" for label in label_of.values()], np.int32)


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

```python docs-test:network
texts, spam = load_sms_spam()
sms_batches = calibration_batches(lambda ids, padding: (ids, padding), *byte_tokens(texts))
q_encoder, _ = mxq.quantize_ptq(encoder, forward, sms_batches, weights=w4)
```

## Audio

### LibriSpeech extract for the Audio Spectrogram Transformer

The pretrained AST reads log-mel frames, which `preprocess_ast_waveform` computes from a waveform
([audio preprocessing](audio_preprocessing.md)). All clips of this extract are from one speaker, so it shows the calls
but is too narrow to calibrate a model for real use. For that, take recordings from your application. For WAV files,
such as those of Speech Commands, `load_ast_wav(path, spec=ast_spec)` also reads the file.

Since version 4, `datasets` decodes audio with `torchcodec`, which needs PyTorch and FFmpeg. With `decode=False`, it
leaves the bytes to another decoder, here `soundfile` (`pip install soundfile`):

```python docs-test:network docs-test:requires=datasets,soundfile
import soundfile
from datasets import Audio, load_dataset

from meristax.audio import get_ast_preprocessing_spec, preprocess_ast_waveform


def load_librispeech_extract(seed: int = 0) -> list[tuple[np.ndarray, int, str]]:
    """Return shuffled ``(waveform in [-1, 1], sampling rate, transcript)`` triples."""
    rows = load_dataset(
        "hf-internal-testing/librispeech_asr_dummy", "clean", split="validation"
    ).cast_column("audio", Audio(decode=False))
    return [
        (*soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32"), row["text"])
        for row in rows.shuffle(seed=seed)
    ]


ast_spec = get_ast_preprocessing_spec("ast_base_patch16_audioset_10_10_0_4593")
frames = np.stack(
    [
        preprocess_ast_waveform(wave, rate, spec=ast_spec)  # (1024, 128)
        for wave, rate, _ in load_librispeech_extract()[:32]
    ]
)
audio_batches = [(frames[i : i + 8],) for i in range(0, 32, 8)]
ast = mxam.ast_base_patch16_audioset_10_10_0_4593(pretrained=True)
q_ast, report = mxq.quantize_ptq(ast, forward, audio_batches, weights=w4)
```

### Spoken Arabic Digit for a model of your own

This set holds no audio, only 13 MFCCs (a compact description of the spectrum) per frame. No published model reads them.
Utterances have 4 to 93 frames, so 96 frames keep all of them whole:

```python
ARABIC_DIGITS_URL = "https://archive.ics.uci.edu/static/public/195/spoken+arabic+digit.zip"
ARABIC_DIGITS_SHA256 = "3c8c83404289c49631605421830872be337d92d887e61798385aacbe9423010d"


def load_spoken_arabic_digits(
    split: str = "Train", *, frames: int = 96, bins: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(N, frames, bins)`` features, zero-padded at the end, and digit labels.

    Blank lines separate the utterances. All those of digit 0 come first, then those of
    digit 1, and so on. The speakers of the split ``"Test"`` do not occur in ``"Train"``.
    """
    with zipfile.ZipFile(fetch(ARABIC_DIGITS_URL, ARABIC_DIGITS_SHA256)) as archive:
        lines = archive.read(f"{split}_Arabic_Digit.txt").decode("ascii").splitlines()
    starts = [i for i, line in enumerate(lines) if not line.strip()] + [len(lines)]
    spoken = [
        np.array([line.split() for line in lines[a + 1 : b]], np.float32)
        for a, b in itertools.pairwise(starts)
        if b > a + 1
    ]
    features = np.zeros((len(spoken), frames, bins), np.float32)
    for row, utterance in zip(features, spoken):
        row[: len(utterance), : utterance.shape[1]] = utterance[:frames]
    return features, np.repeat(np.arange(10), len(spoken) // 10)
```

```python docs-test:network
mfccs, digits = load_spoken_arabic_digits("Train")
mean, std = mfccs.mean((0, 1)), mfccs.std((0, 1)) + 1e-6
small_ast = mxam.ast_tiny_patch16_224(
    input_tdim=96, input_fdim=16, dim=64, num_heads=4, depths=[2], num_classes=10, key=jr.key(2)
)
mfcc_batches = calibration_batches(lambda x: ((x - mean) / std,), mfccs)
q_small_ast, _ = mxq.quantize_ptq(small_ast, forward, mfcc_batches, weights=w4)
```

## Images with Text

This example uses the photos and captions that `load_flickr8k` returned, and the tokenizer of the text example. In
EmbeddingGemma 2, a photo passes through the vision tower and the text tower, and a caption only through the text tower.
So the photos come first:

```python docs-test:network docs-test:requires=datasets,PIL,tokenizers
photo_examples = [
    prepare_input(images=image, image_max_soft_tokens=70, tokenizer=tokenizer)
    for image, _ in pairs[:100]
]
caption_examples = [
    prepare_input(text=caption, task="Retrieval", tokenizer=tokenizer) for _, caption in pairs[:40]
]
pair_batches = [
    collate_inputs(kind[i : i + 20], text_pad_multiple=128)
    for kind in (photo_examples, caption_examples)
    for i in range(0, len(kind), 20)
]
two_towers = mxmm.embeddinggemma2(pretrained=True, modalities=("text", "vision"))
q_two_towers, report = mxq.quantize_ptq(two_towers, forward, pair_batches, weights=w4)
```

## Time Series and Tables

Both examples use the HAR dataset. It has the raw acceleration of each window, and 561 features computed from it. The
people in the test set do not occur in the training set.

```python
HAR_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
HAR_SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


def read_har(split: str, names: list[str]) -> list[np.ndarray]:
    # The archive holds another archive.
    with zipfile.ZipFile(fetch(HAR_URL, HAR_SHA256)) as outer:
        inner = zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip")))
    return [
        np.loadtxt(io.BytesIO(inner.read(f"UCI HAR Dataset/{split}/{name}_{split}.txt")))
        for name in names
    ]


def load_har_signals(split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """Return body acceleration in g, ``(N, 3, 128)`` for x, y and z, and labels."""
    *axes, labels = read_har(split, [f"Inertial Signals/body_acc_{axis}" for axis in "xyz"] + ["y"])
    return np.stack(axes, axis=1).astype(np.float32), labels.astype(np.int32) - 1


def load_har_features(split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """Return 561 features per window, ``(N, 561)`` in [-1, 1], and labels from 0 to 5."""
    features, labels = read_har(split, ["X", "y"])
    return features.astype(np.float32), labels.astype(np.int32) - 1
```

### Time series: T0

`T0.predict` takes a whole batch and scales the raw values itself, so `fn` needs no `jax.vmap`:

```python docs-test:network
signals, activities = load_har_signals("train")
t0 = mxtsm.t0_alpha(pretrained=True)


@eqx.filter_jit
def forecast(model, windows):  # 96 samples in, 32 samples forecast
    return model.predict(windows, 32).quantiles


window_batches = calibration_batches(lambda x: (x[..., :96],), signals)
q_t0, report = mxq.quantize_ptq(t0, forecast, window_batches, weights=w4)
```

### Tables: TabPFN

TabPFN reads a whole table at once: rows with known labels, then rows to classify. So one batch is one table, and 8
tables with 384 rows each are enough to start with:

```python docs-test:network
KNOWN_ROWS = 256
har_features, har_labels = load_har_features("train")
rng = np.random.default_rng(0)
columns = rng.permutation(561)[:64]
tables = []
for _ in range(8):
    rows = rng.permutation(len(har_features))[: KNOWN_ROWS + 128]
    # The model reads the first KNOWN_ROWS labels only.
    tables.append((har_features[rows][:, columns], har_labels[rows]))
tabpfn = mxtm.tabpfn_v3_classifier_default(pretrained=True)


@eqx.filter_jit
def classify(model, values, labels):
    return model(values, labels, KNOWN_ROWS, inference=True)


q_tabpfn, report = mxq.quantize_ptq(tabpfn, classify, tables, weights=w4)
```

## Next Steps

Compare the quantized model with the floating-point model on held-out data, with the metric of your task. The
[quantization guide](quantization.md#measured-results) shows what to expect for these models, and how to choose a
method.
