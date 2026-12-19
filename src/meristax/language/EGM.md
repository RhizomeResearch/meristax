# meristax.language

## Overview

Language modality: a transformer text encoder that turns token ids into a pooled sequence embedding, six named TIPS text
variant factories, a CLIP-style causal text transformer that returns per-token features, the modality-neutral block
stack both are built on, a padding-aware average pool, and JAX-free Rust `tokenizers` wrappers (`load_tokenizer_json`,
`SentencePieceTokenizer`, and `ClipBpeTokenizer`). Package root exports are lazy (PEP 562 `__getattr__`) so importing
tokenizers never initializes JAX or mutates `_MODEL_REGISTRY`.

## Interface

- `TextTransformerEncoder(dim, mlp_ratio, depth, num_heads, vocab_size, *, key, scale_sqrt_depth=True, act_layer=jax.nn.gelu, temperature=-1.0, weight_init="jax")`
  \[models.py:TextTransformerEncoder\]: registered as model `"text_transformer_encoder"` with `modality="language"`.
  - `__call__(ids, padding_mask, key=None, inference=None)` returns a pooled `(dim,)` embedding
    \[models.py:TextTransformerEncoder.__call__\].
  - `features(...)` returns final-LayerNorm tokens `(seqlen, dim)` [models.py:TextTransformerEncoder.features].
  - `intermediate_features(..., indices=None, n_last_blocks=None)` returns selected block outputs
    [models.py:TextTransformerEncoder.intermediate_features].
  - `posemb(min_timescale=1, max_timescale=10000, seq_len=None, position=None)` returns sinusoidal embeddings
    `(seq_len, dim)` [models.py:TextTransformerEncoder.posemb].
- Six named TIPS text factories built from `_TIPS_TEXT_REGISTRY` via
  `build_model_variant(..., allow_pretrained_overrides=False, pretrained_label="TIPS")`: `tips_vits14_hr_text`,
  `tips_vitb14_hr_text`, `tips_vitl14_hr_text`, `tips_vitso400m14_hr_text`, `tips_vitg14_hr_text`, `tips_vitg14_lr_text`
  [models.py:\_TIPS_TEXT_REGISTRY].
- `TransformerEncoderStack(dim, depth, num_heads, mlp_ratio, *, key, act_layer=jax.nn.gelu, weight_init="default")`
  called as `(x, key=None, inference=None, mask=None, *, attn_mask=None, ffn_mask=None, valid_mask=None)`, plus
  `intermediate_features`; a tuple of core `AttentionBlock`s [models.py:TransformerEncoderStack].
- `CausalTextTransformer(dim, mlp_ratio, depth, num_heads, vocab_size, context_length, *, key, out_dim=None, act_layer=jax.nn.gelu, weight_init="torch_mha")`
  \[models.py:CausalTextTransformer\]: registered as model `"causal_text_transformer"` with `modality="language"`. Both
  `__call__` and `features` take `(token_ids, padding_mask, key=None, inference=True)` of length `context_length` and
  return per-token features `(context_length, out_dim)`, or `(context_length, dim)` without a projection
  [models.py:CausalTextTransformer.features].
- `sam31_text(pretrained=False, inference_mode=True, **kwargs)`: the 32-token, 1024-wide, 24-block text encoder with a
  projection to 256 and exact GELU, built from `_CAUSAL_TEXT_REGISTRY` [models.py:sam31_text]. `pretrained=True` with
  any config override raises `ValueError` [../core/factory.py:build_model_variant].
- `global_avg_pooling(inputs, compatible_paddings, pooling_dims, epsilon=1e-8)` [models.py:global_avg_pooling].
- `load_tokenizer_json(*, identifier=None, url=None, path=None, expected_sha256=None) -> tokenizers.Tokenizer`
  \[tokenizers.py:load_tokenizer_json\]: shared SHA-256- and 64 MiB-bounded Rust `tokenizers` JSON loader.
- `SentencePieceTokenizer(identifier=None, url=None, path=None, expected_sha256=None)` with
  `encode(input_text, max_length=64, lowercase=True) -> (token_ids, padding_mask)` and
  `download(url, expected_sha256=None) -> Path` [tokenizers.py:SentencePieceTokenizer].
- `ClipBpeTokenizer(context_length=32, path=None)` with `encode(texts) -> (token_ids, padding_mask)`, both NumPy arrays
  of shape `(len(texts), context_length)`, `int32` and `bool` [tokenizers.py:ClipBpeTokenizer].
- Both tokenizers take `path` as a `str` or `os.PathLike[str]` and expand `~` \[tokenizers.py:load_tokenizer_json,
  tokenizers.py:ClipBpeTokenizer.__init__\].

## Invariants

- Importing `meristax.language` or any tokenizer symbol (`load_tokenizer_json`, `SentencePieceTokenizer`,
  `ClipBpeTokenizer`) never imports `jax`, `equinox`, or `meristax.language.models` \[__init__.py:__getattr__\].
- `padding_mask` uses `1` for padding and `0` for valid tokens in `SentencePieceTokenizer` and `TextTransformerEncoder`,
  computed strictly from `len(encoding.ids)` so `<unk>` id `0` stays valid and empty input `[]` returns shape
  `(0, max_length)` `int32` arrays [tokenizers.py:SentencePieceTokenizer.encode]. `max_length <= 0` raises `ValueError`.
- `CausalTextTransformer` lets each token attend only to itself and earlier tokens; `padding_mask` uses `True` for
  padding. It marks rows for projection and attention observers independently of causal visibility
  [models.py:CausalTextTransformer.\_attention_mask].
- `ClipBpeTokenizer` cleans text with stdlib `html.unescape` (twice), `unicodedata.normalize("NFC")`, whitespace
  collapse, and lowercasing, then runs Rust `tokenizers` BPE (`end_of_word_suffix="</w>"`) with registered special start
  and end tokens; `encode` raises `TypeError` for a single `str` [tokenizers.py:ClipBpeTokenizer.encode].
- Token embeddings are multiplied by `sqrt(dim)` when `scale_sqrt_depth` is set, then sinusoidal position embeddings are
  added in the embedding dtype [models.py:TextTransformerEncoder.\_prepare_tokens].
- `global_avg_pooling` accumulates in float32 for `bfloat16` and `float16` inputs and returns the input dtype
  [models.py:global_avg_pooling].
- Block keys are split with `split_for_mode`, so a missing key is allowed only under `inference=True`
  \[models.py:TransformerEncoderStack.__call__\].
- `load_tokenizer_json` returns the editable `tokenizers` 1.x configuration. Each wrapper compiles once. CLIP uses
  `BPE(byte_level=True)` with a separate regex split. SentencePiece overrides JSON padding and truncation at encode time
  to retain its own length and mask conventions.
- `load_tokenizer_json` requires exactly one of `identifier`, `url`, or `path`, validates `expected_sha256` before
  checking the `tokenizers` extra, checks `_require_tokenizers()` before any Hub or HTTP download, enforces
  `http://`/`https://`, `_MAX_TOKENIZER_BYTES` (64 MiB), and mandatory SHA-256 verification, and raises an actionable
  `ValueError` naming `tokenizer.json` for binary `.model` inputs [tokenizers.py:load_tokenizer_json]. The
  `sentencepiece_tips` identifier pins `text/tokenizer.json` in `RhizomeResearch/tips-vitb14-hr`. Conversion with
  `models/tips_text.py --convert-tokenizer --tokenizer-python PATH` checks IDs and masks through
  `SentencePieceTokenizer.encode` against TensorFlow Text before atomically replacing the output.

## Side Effects

- `_require_tokenizers()` imports the backend lazily and raises `ImportError` naming the extra for a missing or
  incompatible backend. Leave the process-wide thread limit to the caller.
- `identifier` downloads through `huggingface_hub` into the Hugging Face cache [../\_hub.py:download_single_file]; `url`
  downloads lazily import `httpx` and write atomically to `~/.cache/meristax/tokenizers/<sha256(url)[:16]>/`.
- `ClipBpeTokenizer` reads the MIT CLIP vocabulary from `data/bpe_simple_vocab_16e6.txt.gz` or `path` without touching
  the network \[tokenizers.py:ClipBpeTokenizer.__init__\].
- Importing `models.py` registers `TextTransformerEncoder` and `CausalTextTransformer` in the global model registry
  [models.py:TextTransformerEncoder, models.py:CausalTextTransformer].

## Verification

- Run: `devenv shell -- uv run pytest tests/language/test_models.py tests/language/test_tokenizers.py -q`
