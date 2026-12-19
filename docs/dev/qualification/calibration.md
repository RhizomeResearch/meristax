# calibration qualification

These supplemental checks use the setup in the [guide](../../how-to/calibration.md). Run live examples with the opt-in
test documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Fashion-MNIST from its files

```python docs-test:network
import functools
import gzip
import io
import itertools
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
import meristax.audio.models as mxam
import meristax.multimodal.models as mxmm
import meristax.tabular.models as mxtm
import meristax.timeseries.models as mxtsm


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


FASHION_MNIST_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FASHION_MNIST_SHA256 = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


def load_fashion_mnist(split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """Return uint8 images ``(N, 28, 28)`` and labels ``(N,)``; *split* is train or t10k."""

    def read(kind: str, header_bytes: int) -> np.ndarray:
        name = f"{split}-{kind}-ubyte.gz"
        path = fetch(FASHION_MNIST_URL + name, FASHION_MNIST_SHA256[name])
        with gzip.open(path) as file:
            return np.frombuffer(file.read(), np.uint8, offset=header_bytes)

    return read("images-idx3", 16).reshape(-1, 28, 28), read("labels-idx1", 8)


train_images, train_labels = load_fashion_mnist("train")
q_vit, _ = mxq.quantize_ptq(vit, forward, calibration_batches(grey_input, train_images), weights=w4)

# 224 x 224 pixels instead of the 518 x 518 of the checkpoint.
dinov2 = mxvm.dinov2_vits14_reg(pretrained=True, dynamic_img_size=True)
q_dinov2, report = mxq.quantize_ptq(
    dinov2, forward, calibration_batches(imagenet_input, train_images), weights=w4
)
print(report.summary())
```

## Fashion-MNIST streamed from the Hub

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

## Photos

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

## SciFact for a search model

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

## SMS Spam for a model of your own

```python docs-test:network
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


texts, spam = load_sms_spam()
sms_batches = calibration_batches(lambda ids, padding: (ids, padding), *byte_tokens(texts))
q_encoder, _ = mxq.quantize_ptq(encoder, forward, sms_batches, weights=w4)
```

## LibriSpeech extract for the Audio Spectrogram Transformer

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

## Spoken Arabic Digit for a model of your own

```python docs-test:network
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


mfccs, digits = load_spoken_arabic_digits("Train")
mean, std = mfccs.mean((0, 1)), mfccs.std((0, 1)) + 1e-6
small_ast = mxam.ast_tiny_patch16_224(
    input_tdim=96, input_fdim=16, dim=64, num_heads=4, depths=[2], num_classes=10, key=jr.key(2)
)
mfcc_batches = calibration_batches(lambda x: ((x - mean) / std,), mfccs)
q_small_ast, _ = mxq.quantize_ptq(small_ast, forward, mfcc_batches, weights=w4)
```

## Images with Text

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

## Time series: T0

```python docs-test:network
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


signals, activities = load_har_signals("train")
t0 = mxtsm.t0_alpha(pretrained=True)


@eqx.filter_jit
def forecast(model, windows):  # 96 samples in, 32 samples forecast
    return model.predict(windows, 32).quantiles


window_batches = calibration_batches(lambda x: (x[..., :96],), signals)
q_t0, report = mxq.quantize_ptq(t0, forecast, window_batches, weights=w4)
```

## Tables: TabPFN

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
