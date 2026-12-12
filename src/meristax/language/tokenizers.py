import gzip
import hashlib
import html
import importlib.resources
import io
import os
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from meristax import _hub
from meristax._io import (
    atomic_file,
    copy_response,
    read_verified,
    require_sha256,
    response_sha256,
    validate_sha256,
    verify_cached_file,
    write_sha256_record,
)

# Tokenizer JSON files (including large multimodal vocabularies) stay under 64 MiB.
_MAX_TOKENIZER_BYTES = 64 * 1024 * 1024

_CLIP_VOCABULARY_FILE = "bpe_simple_vocab_16e6.txt.gz"
# The vocabulary file lists more merges than the 49,408 tokens CLIP uses:
# 512 byte symbols, 48,894 merges and the two special tokens.
_CLIP_MAX_MERGES = 49152 - 256 - 2
_CLIP_START_TOKEN = "<|startoftext|>"
_CLIP_END_TOKEN = "<|endoftext|>"
_CLIP_TOKEN_PATTERN = (
    r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d"
    r"|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"
)
_WHITESPACE_RE = re.compile(r"\s+")

__all__ = [
    "ClipBpeTokenizer",
    "SentencePieceTokenizer",
    "load_tokenizer_json",
]


def _fetch_tokenizer(url: str, expected_sha256: str | None) -> tuple[Path, bytes]:
    """Return the cached path of the tokenizer at *url* and the bytes verified there."""
    if not (url.startswith(("http://", "https://"))):
        raise ValueError("Tokenizer URL must start with http:// or https://.")
    if expected_sha256 is not None:
        expected_sha256 = validate_sha256(expected_sha256, label="expected_sha256")

    fname = Path(urlparse(url).path).name
    # Key the cache by the full URL so a pinned repository revision never reuses
    # a same-named file downloaded from another revision or host.
    url_digest = hashlib.sha256(url.encode()).hexdigest()[:16]
    model_file_path = (
        Path("~/.cache/meristax/tokenizers").expanduser() / url_digest / fname
    )

    if model_file_path.exists():
        with model_file_path.open("rb") as handle:
            content = handle.read(_MAX_TOKENIZER_BYTES + 1)
        if len(content) <= _MAX_TOKENIZER_BYTES:
            if verify_cached_file(model_file_path, expected_sha256, content=content):
                return model_file_path, content
        elif expected_sha256 is None:
            # With a trusted digest an oversized file is stale like any other
            # mismatch; without one, nothing says what should replace it.
            raise ValueError(
                f"Cached tokenizer {model_file_path!s} exceeds the "
                f"{_MAX_TOKENIZER_BYTES}-byte size limit. Delete the file to "
                "download it again."
            )

    # Imported on first download so importing Meristax never pays for it.
    import httpx

    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        trusted_checksum = expected_sha256 or response_sha256(response)
        if trusted_checksum is None:
            raise ValueError(
                f"No trusted SHA-256 digest for {url}: the server sent no "
                "SHA-256 ETag. Pass expected_sha256."
            )
        buffer = io.BytesIO()
        actual_checksum = copy_response(
            response, buffer, _MAX_TOKENIZER_BYTES, label=f"Download for {url}"
        )
    require_sha256(actual_checksum, trusted_checksum, label=f"Tokenizer {url}")
    content = buffer.getvalue()

    with atomic_file(model_file_path) as temporary:
        temporary.write_bytes(content)
        write_sha256_record(model_file_path, actual_checksum, source=temporary)
    return model_file_path, content


def _require_tokenizers():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        import tokenizers
    except ImportError as exc:
        raise ImportError(
            "`tokenizers` is required for Meristax tokenizers. Install Meristax "
            "with the 'tokenizers' extra (for example, "
            'pip install "meristax[tokenizers]").'
        ) from exc
    return tokenizers


def load_tokenizer_json(
    *,
    identifier: str | None = None,
    url: str | None = None,
    path: str | os.PathLike[str] | None = None,
    expected_sha256: str | None = None,
) -> Any:
    """Load a verified Hugging Face ``tokenizers`` JSON tokenizer.

    Pass exactly one of *identifier*, *url*, or *path*:

    - *identifier*: a tokenizer pinned in this release's manifest, downloaded
      into the Hugging Face cache and verified against its pinned SHA-256.
    - *url*: an ``http://`` or ``https://`` file cached under
      ``~/.cache/meristax/tokenizers`` and verified against *expected_sha256*
      or the server's SHA-256 ``ETag``.
    - *path*: a local ``tokenizer.json`` file, optionally verified against
      *expected_sha256*.

    Raises:
        ValueError: If source arguments are invalid, verification or size
            limits fail, or the file is not valid ``tokenizer.json`` (including
            legacy binary SentencePiece ``.model`` files).
        FileNotFoundError: If *path* does not exist.
        ImportError: If the ``tokenizers`` extra is not installed.
    """
    sources = {"identifier": identifier, "url": url, "path": path}
    given = [name for name, value in sources.items() if value]
    if len(given) != 1:
        raise ValueError(
            "Pass exactly one of identifier, url or path; got "
            f"{', '.join(given) or 'none'}."
        )
    if identifier and expected_sha256 is not None:
        raise ValueError(
            "expected_sha256 applies to url= and path=: a published tokenizer "
            "is checked against the SHA-256 this release pins."
        )
    if expected_sha256 is not None:
        expected_sha256 = validate_sha256(expected_sha256, label="expected_sha256")
    tokenizers_mod = _require_tokenizers()

    if url:
        _, content = _fetch_tokenizer(url, expected_sha256)
        label = f"Tokenizer {url}"
    else:
        if identifier:
            # download_single_file checked the cached file, but it can change
            # before it is read, so the bytes loaded are hashed again.
            file, expected_sha256 = _hub.download_single_file(identifier)
            label = f"Tokenizer {identifier!r}"
        else:
            assert path is not None
            file, label = Path(path).expanduser(), f"Tokenizer {path!s}"
        content = bytes(
            read_verified(
                file, expected_sha256, max_bytes=_MAX_TOKENIZER_BYTES, label=label
            )
        )

    try:
        return tokenizers_mod.Tokenizer.from_buffer(content)
    except Exception as exc:
        raise ValueError(
            f"{label} could not be parsed as a Hugging Face `tokenizer.json` "
            "file. Binary SentencePiece `.model` files are not supported; "
            "provide a Rust `tokenizers` JSON file (`tokenizer.json`)."
        ) from exc


class SentencePieceTokenizer:
    """SentencePiece-compatible tokenizer backed by Rust ``tokenizers`` JSON."""

    def __init__(
        self,
        identifier: str | None = None,
        url: str | None = None,
        path: str | os.PathLike[str] | None = None,
        expected_sha256: str | None = None,
    ):
        """Load a published, downloaded or local ``tokenizer.json`` model.

        Pass exactly one source:

        - *identifier*: a tokenizer this release publishes, such as
          ``"sentencepiece_tips"``. It is fetched into the Hugging Face cache
          at the commit this release pins and checked against the pinned
          SHA-256.
        - *url*: an ``http://`` or ``https://`` file, cached under
          ``~/.cache/meristax/tokenizers`` and checked against
          *expected_sha256*, else against the SHA-256 the server sends as its
          ETag.
        - *path*: a local ``tokenizer.json`` file, checked against
          *expected_sha256* when given.

        Raises:
            ValueError: If not exactly one source is given, *expected_sha256*
                is given with *identifier*, *identifier* is not published in
                this release, the file does not match its trusted SHA-256, or
                the payload is not valid ``tokenizer.json``.
            FileNotFoundError: If *path* does not exist.
            ImportError: If the ``tokenizers`` extra is not installed.
        """
        self.tokenizer = load_tokenizer_json(
            identifier=identifier,
            url=url,
            path=path,
            expected_sha256=expected_sha256,
        )
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

    def download(self, url: str, expected_sha256: str | None = None) -> Path:
        """Download and cache the tokenizer file at *url*.

        The file must match ``expected_sha256`` or, without it, the SHA-256 the
        server sends as its ETag. A cached file that does not match
        ``expected_sha256`` is downloaded again; without it, the cached file
        must match the digest recorded when it was downloaded.
        """
        model_file_path, _ = _fetch_tokenizer(url, expected_sha256)
        return model_file_path

    def encode(
        self,
        input_text: str | Sequence[str],
        max_length: int = 64,
        lowercase: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(token_ids, padding_mask)`` ``int32`` arrays.

        ``padding_mask`` uses ``1`` for padding tokens and ``0`` for valid
        tokens, matching :class:`TextTransformerEncoder`.
        """
        if (
            isinstance(max_length, bool)
            or not isinstance(max_length, int)
            or max_length <= 0
        ):
            raise ValueError("max_length must be a positive integer.")
        texts = [input_text] if isinstance(input_text, str) else list(input_text)
        if not texts:
            return (
                np.zeros((0, max_length), dtype=np.int32),
                np.ones((0, max_length), dtype=np.int32),
            )
        if lowercase:
            # Match TensorFlow `tf.strings.lower`: ASCII-only lowercasing.
            texts = [text.encode("utf-8").lower().decode("utf-8") for text in texts]
        encodings = self.tokenizer.encode_batch(texts, add_special_tokens=False)
        token_ids = np.zeros((len(texts), max_length), dtype=np.int32)
        padding_mask = np.ones((len(texts), max_length), dtype=np.int32)
        for row, encoding in enumerate(encodings):
            ids = encoding.ids[:max_length]
            valid_len = len(ids)
            if valid_len > 0:
                token_ids[row, :valid_len] = ids
                padding_mask[row, :valid_len] = 0
        return token_ids, padding_mask


# The CLIP vocabulary symbol mapping below is adapted from OpenAI CLIP's
# clip/simple_tokenizer.py (https://github.com/openai/CLIP), MIT License,
# Copyright (c) 2021 OpenAI.
def _clip_byte_encoder() -> dict[int, str]:
    """Map every byte to a printable character, so BPE never sees whitespace."""
    printable = [
        *range(ord("!"), ord("~") + 1),
        *range(ord("¡"), ord("¬") + 1),
        *range(ord("®"), ord("ÿ") + 1),
    ]
    characters = printable[:]
    remapped = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            characters.append(256 + remapped)
            remapped += 1
    return dict(zip(printable, map(chr, characters), strict=True))


def _clean_clip_text(text: str) -> str:
    text = html.unescape(html.unescape(text))
    text = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


class ClipBpeTokenizer:
    """CLIP byte-level BPE tokenizer backed by Rust ``tokenizers``.

    Reads the CLIP vocabulary shipped with Meristax, or the gzipped merges file at
    ``path``. Requires the ``tokenizers`` extra.
    """

    def __init__(
        self, context_length: int = 32, path: str | os.PathLike[str] | None = None
    ):
        tokenizers_mod = _require_tokenizers()
        vocabulary = (
            importlib.resources.files("meristax.language")
            / "data"
            / _CLIP_VOCABULARY_FILE
            if path is None
            else Path(path).expanduser()
        )
        lines = gzip.decompress(vocabulary.read_bytes()).decode("utf-8").split("\n")
        merges = [
            (parts[0], parts[1])
            for line in lines[1 : _CLIP_MAX_MERGES + 1]
            if len(parts := line.split()) == 2
        ]

        self.context_length = context_length
        byte_symbols = list(_clip_byte_encoder().values())
        symbols = [
            *byte_symbols,
            *(symbol + "</w>" for symbol in byte_symbols),
            *("".join(merge) for merge in merges),
            _CLIP_START_TOKEN,
            _CLIP_END_TOKEN,
        ]
        vocab = {symbol: index for index, symbol in enumerate(symbols)}
        self._start_id = vocab[_CLIP_START_TOKEN]
        self._end_id = vocab[_CLIP_END_TOKEN]

        tokenizer = tokenizers_mod.Tokenizer(
            tokenizers_mod.models.BPE(
                vocab=vocab,
                merges=merges,
                end_of_word_suffix="</w>",
            )
        )
        tokenizer.pre_tokenizer = tokenizers_mod.pre_tokenizers.Sequence(
            [
                tokenizers_mod.pre_tokenizers.Split(
                    tokenizers_mod.Regex(_CLIP_TOKEN_PATTERN),
                    behavior="removed",
                    invert=True,
                ),
                tokenizers_mod.pre_tokenizers.ByteLevel(
                    add_prefix_space=False,
                    use_regex=False,
                ),
            ]
        )
        tokenizer.add_special_tokens([_CLIP_START_TOKEN, _CLIP_END_TOKEN])
        tokenizer.no_padding()
        tokenizer.no_truncation()
        self._tokenizer = tokenizer

    def encode(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(token_ids, padding_mask)`` arrays of shape ``(N, context_length)``.

        ``padding_mask`` uses ``True`` for padding. Sequences carry the start and
        end tokens; longer texts are truncated with the end token kept.
        """
        if isinstance(texts, str):
            raise TypeError("encode expects a sequence of strings, not a single str.")

        cleaned = [_clean_clip_text(text) for text in texts]
        encodings = (
            self._tokenizer.encode_batch(cleaned, add_special_tokens=False)
            if cleaned
            else []
        )
        token_ids = np.zeros((len(texts), self.context_length), dtype=np.int32)
        padding_mask = np.ones((len(texts), self.context_length), dtype=bool)
        for row, encoding in enumerate(encodings):
            sequence = [self._start_id, *encoding.ids, self._end_id]
            if len(sequence) > self.context_length:
                sequence = [*sequence[: self.context_length - 1], self._end_id]
            token_ids[row, : len(sequence)] = sequence
            padding_mask[row, : len(sequence)] = False
        return token_ids, padding_mask
