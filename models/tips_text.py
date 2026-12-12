"""Convert the TIPS text checkpoints and SentencePiece tokenizer.

Each converted checkpoint directory also holds the TIPS Rust ``tokenizers``
JSON tokenizer as ``tokenizer.json``, converted from upstream
``sentencepiece.model`` with exact parity against
``tensorflow_text.SentencepieceTokenizer``.
"""

import argparse
import hashlib
import sys
from functools import partial
from pathlib import Path

if __name__ == "__main__":
    # Import siblings as ``models.*`` from the root, not ``models/`` itself,
    # where ``models/ast.py`` would shadow the standard library's ``ast``.
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np
from models._conversion import (
    Tolerance,
    add_checkpoint_arguments,
    add_output_arguments,
    existing_directory,
    existing_file,
    pending_variants,
    resolve_checkpoints,
    save_converted,
    verify_upstream,
)

from meristax.conversion.utils import convert_torch_to_equinox
from meristax.language.models import TextTransformerEncoder

CHECKPOINT_FILENAMES = {
    "tips_vits14_hr_text": "tips_oss_s14_highres_distilled_text.npz",
    "tips_vitb14_hr_text": "tips_oss_b14_highres_distilled_text.npz",
    "tips_vitl14_hr_text": "tips_oss_l14_highres_distilled_text.npz",
    "tips_vitso400m14_hr_text": "tips_oss_so400m14_highres_largetext_distilled_text.npz",
    "tips_vitg14_hr_text": "tips_oss_g14_highres_text.npz",
    "tips_vitg14_lr_text": "tips_oss_g14_lowres_text.npz",
}
UPSTREAM_SPM_SHA256 = "4c40e7723348d5d9a3d3c2bdcec5120d97fb29edfe1bf118b4494bce02fc7624"
TOKENIZER_FILENAME = "tokenizer.json"
TOKENIZER_SHA256 = "627c012925ed6bac201a7e17a2e61f879f7d0c8392bf75a7694b6390fe323bf7"
TOLERANCE = Tolerance(max_mean_absolute_error=1e-5)

_TOKENIZER_PARITY_CORPUS = (
    "a photo of a dog",
    "Hello world",
    "  multiple   spaces\tand\nnewlines  ",
    "HELLO WORLD! 12345, foo-bar_baz.",
    "Café résumé naïve 東京",
    "",
    " ".join(["sentencepiece"] * 80),
    "☃ unknown unicode token ☃",
)

BASE_CONFIG = {"vocab_size": 32000, "scale_sqrt_depth": True, "act_layer": "relu"}
CONFIGS = {
    "tips_vits14_hr_text": {
        "dim": 384,
        "num_heads": 6,
        "depth": 12,
        "mlp_ratio": 4.0,
        "temperature": 0.005497702397406101,
    },
    "tips_vitb14_hr_text": {
        "dim": 768,
        "num_heads": 12,
        "depth": 12,
        "mlp_ratio": 4.0,
        "temperature": 0.00397537462413311,
    },
    "tips_vitl14_hr_text": {
        "dim": 1024,
        "num_heads": 16,
        "depth": 12,
        "mlp_ratio": 4.0,
        "temperature": 0.004205586854368448,
    },
    "tips_vitso400m14_hr_text": {
        "dim": 1152,
        "num_heads": 16,
        "depth": 27,
        "mlp_ratio": 4304 / 1152,
        "temperature": 0.002699660835787654,
    },
    "tips_vitg14_hr_text": {
        "dim": 1536,
        "num_heads": 24,
        "depth": 12,
        "mlp_ratio": 4.0,
        "temperature": 0.003517505945637822,
    },
    "tips_vitg14_lr_text": {
        "dim": 1536,
        "num_heads": 24,
        "depth": 12,
        "mlp_ratio": 4.0,
        "temperature": 0.003806645981967449,
    },
}


def upstream_text_config(cfg: dict) -> dict:
    """The configuration of the upstream ``TextEncoder`` with Meristax's *cfg*."""
    return {
        "hidden_size": cfg["dim"],
        "mlp_dim": round(cfg["dim"] * cfg["mlp_ratio"]),
        "num_heads": cfg["num_heads"],
        "num_layers": cfg["depth"],
    }


def embed(model, ids: np.ndarray, paddings: np.ndarray, key: jax.Array) -> jax.Array:
    """The embeddings the conversion is checked on."""
    return model(jnp.asarray(ids), jnp.asarray(paddings), key=key)


def _encode_tf_reference(
    model_bytes: bytes, texts: list[str], *, max_length: int, lowercase: bool
):
    import tensorflow as tf
    import tensorflow_text

    tokenizer = tensorflow_text.SentencepieceTokenizer(
        model=model_bytes, add_eos=False, add_bos=False
    )
    text = tf.strings.lower(texts) if lowercase else texts
    ragged_tokens = tokenizer.tokenize(text)
    token_lengths = ragged_tokens.row_lengths()
    tokens = ragged_tokens.to_tensor(default_value=0)
    curr_len = tokens.shape[1]
    if curr_len > max_length:
        tokens = tokens[:, :max_length]
    else:
        tokens = tf.pad(tokens, [[0, 0], [0, max_length - curr_len]], constant_values=0)
    valid_lengths = tf.minimum(token_lengths, max_length)
    padding_mask = 1 - tf.sequence_mask(
        valid_lengths, maxlen=max_length, dtype=tf.int32
    )
    return tokens.numpy().astype(np.int32), padding_mask.numpy().astype(np.int32)


def _encode_rust_tokenizer(
    tokenizer, texts: list[str], *, max_length: int, lowercase: bool
):
    if lowercase:
        texts = [t.encode("utf-8").lower().decode("utf-8") for t in texts]
    tokenizer.no_padding()
    tokenizer.no_truncation()
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    token_ids = np.zeros((len(texts), max_length), dtype=np.int32)
    padding_mask = np.ones((len(texts), max_length), dtype=np.int32)
    for row, encoding in enumerate(encodings):
        ids = encoding.ids[:max_length]
        if ids:
            token_ids[row, : len(ids)] = ids
            padding_mask[row, : len(ids)] = 0
    return token_ids, padding_mask


def _convert_sentencepiece_tokenizer(source: Path, output: Path) -> str:
    """Convert a SentencePiece ``.model`` to Rust ``tokenizers`` JSON and verify TF parity."""
    from tokenizers import (
        AddedToken,
        Regex,
        Tokenizer,
        decoders,
        normalizers,
        pre_tokenizers,
    )
    from tokenizers.models import BPE, Unigram
    from transformers.convert_slow_tokenizer import generate_merges, import_protobuf

    model_pb2 = import_protobuf()
    proto = model_pb2.ModelProto()
    proto.ParseFromString(source.read_bytes())

    vocab_scores = [(piece.piece, piece.score) for piece in proto.pieces]
    model_type = proto.trainer_spec.model_type
    byte_fallback = bool(proto.trainer_spec.byte_fallback)
    if model_type == 1:
        converted = Tokenizer(
            Unigram(
                vocab_scores,
                unk_id=proto.trainer_spec.unk_id,
                byte_fallback=byte_fallback,
            )
        )
        added_types = (3,)
    elif model_type == 2:
        bpe_vocab = {piece: i for i, (piece, _) in enumerate(vocab_scores)}
        merges = generate_merges(bpe_vocab, vocab_scores)
        converted = Tokenizer(
            BPE(
                bpe_vocab,
                merges,
                unk_token=proto.trainer_spec.unk_piece,
                fuse_unk=True,
                byte_fallback=byte_fallback,
                dropout=None,
            )
        )
        added_types = (3, 4)
    else:
        raise ValueError(f"Unsupported SentencePiece model_type={model_type}.")

    spm_added = [
        AddedToken(piece.piece, normalized=False, special=(piece.type == 3))
        for piece in proto.pieces
        if piece.type in added_types
    ]
    if spm_added:
        converted.add_tokens(spm_added)

    norm_steps: list = []
    if proto.normalizer_spec.precompiled_charsmap:
        norm_steps.append(
            normalizers.Precompiled(proto.normalizer_spec.precompiled_charsmap)
        )
    if proto.normalizer_spec.remove_extra_whitespaces:
        norm_steps.append(normalizers.Replace(Regex("^ +| +$"), ""))
        norm_steps.append(normalizers.Replace(Regex(" {2,}"), " "))
    if norm_steps:
        converted.normalizer = normalizers.Sequence(norm_steps)

    prepend_scheme = "always" if proto.normalizer_spec.add_dummy_prefix else "never"
    if proto.normalizer_spec.escape_whitespaces:
        # SentencePiece BPE/Unigram merges can span spaces (`▁`); keep `split=False` for BPE.
        converted.pre_tokenizer = pre_tokenizers.Metaspace(
            replacement="▁",
            prepend_scheme=prepend_scheme,
            split=(model_type == 1),
        )
        converted.decoder = decoders.Sequence(
            [
                decoders.Replace("▁", " "),
                decoders.ByteFallback(),
                decoders.Fuse(),
                decoders.Strip(" ", 1, 0),
            ]
            if byte_fallback
            else [decoders.Metaspace(replacement="▁", prepend_scheme=prepend_scheme)]
        )
    converted.no_padding()
    converted.no_truncation()

    model_bytes = source.read_bytes()
    corpus = list(_TOKENIZER_PARITY_CORPUS)
    for lowercase in (True, False):
        for max_length in (64, 4):
            expected_ids, expected_mask = _encode_tf_reference(
                model_bytes, corpus, max_length=max_length, lowercase=lowercase
            )
            actual_ids, actual_mask = _encode_rust_tokenizer(
                converted, corpus, max_length=max_length, lowercase=lowercase
            )
            if not np.array_equal(actual_ids, expected_ids):
                diffs = [
                    (i, corpus[i], expected_ids[i].tolist(), actual_ids[i].tolist())
                    for i in range(len(corpus))
                    if not np.array_equal(actual_ids[i], expected_ids[i])
                ]
                raise AssertionError(
                    f"Token ID mismatch (lowercase={lowercase}, max_length={max_length}): {diffs[:3]}"
                )
            if not np.array_equal(actual_mask, expected_mask):
                raise AssertionError(
                    f"Padding mask mismatch (lowercase={lowercase}, max_length={max_length})."
                )

    output.parent.mkdir(parents=True, exist_ok=True)
    converted.save(str(output))
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"Converted {source} -> {output} (sha256={digest})")
    return digest


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert TIPS text checkpoints to Meristax."
    )
    parser.add_argument("variants", nargs="*", choices=sorted(CONFIGS))
    parser.add_argument(
        "--convert-tokenizer",
        action="store_true",
        help="Convert a SentencePiece .model file to Rust tokenizers JSON with TF parity check.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination path for --convert-tokenizer.",
    )
    parser.add_argument(
        "--expected-sha256",
        default=UPSTREAM_SPM_SHA256,
        help="Expected SHA-256 of the input .model file for --convert-tokenizer.",
    )
    parser.add_argument(
        "--source-dir",
        type=existing_directory,
        help="Directory containing the upstream `tips` Python package.",
    )
    add_checkpoint_arguments(parser, required=False)
    parser.add_argument(
        "--tokenizer",
        type=existing_file,
        required=True,
        help=f"The upstream TIPS {TOKENIZER_FILENAME} (or .model with --convert-tokenizer).",
    )
    add_output_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--upstream-revision",
        help="Commit of the supplied TIPS source checkout for provenance.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the resolved conversion work.",
    )
    args = parser.parse_args()
    if args.convert_tokenizer:
        if args.output is None:
            parser.error("--convert-tokenizer requires --output.")
        try:
            verify_upstream(args.tokenizer, args.expected_sha256)
        except ValueError as error:
            parser.error(str(error))
        return args

    if args.source_dir is None:
        parser.error("--source-dir is required unless --convert-tokenizer is set.")
    if args.checkpoint_root is None and args.checkpoint is None:
        parser.error("one of --checkpoint-root or --checkpoint is required.")
    variants = args.variants or sorted(CONFIGS)
    args.checkpoint_paths = resolve_checkpoints(
        parser, args, variants, CHECKPOINT_FILENAMES
    )
    try:
        verify_upstream(args.tokenizer, TOKENIZER_SHA256)
    except ValueError as error:
        parser.error(str(error))
    args.variants = pending_variants(parser, args, variants)
    return args


def main():
    args = parse_args()
    if args.convert_tokenizer:
        if args.dry_run:
            print(f"convert_tokenizer: {args.tokenizer} -> {args.output}")
            return
        _convert_sentencepiece_tokenizer(args.tokenizer, args.output)
        return
    for variant in args.variants:
        print(
            f"{variant}: source={args.source_dir} "
            f"checkpoint={args.checkpoint_paths[variant]} "
            f"upstream_revision={args.upstream_revision} seed={args.seed} "
            f"output={args.output_dir / variant}"
        )
    if args.dry_run:
        return

    try:
        import torch

        sys.path.insert(0, str(args.source_dir))
        from tips import text_encoder
    except ImportError as exc:
        raise ImportError(
            "`torch` and the upstream `tips` package are required"
        ) from exc

    key = jax.random.PRNGKey(args.seed)
    rng = np.random.default_rng(args.seed)
    for name in args.variants:
        print(f"Converting {name}...")
        cfg = BASE_CONFIG | CONFIGS[name]
        weights_text = dict(np.load(args.checkpoint_paths[name], allow_pickle=False))
        temperature = float(weights_text.pop("temperature"))
        if cfg["temperature"] != temperature:
            raise ValueError(
                f"{name}: configured temperature {cfg['temperature']} differs from "
                f"the checkpoint's {temperature}."
            )
        model_text = text_encoder.TextEncoder(
            upstream_text_config(cfg), vocab_size=cfg["vocab_size"]
        )
        model_text.load_state_dict(
            {k: torch.from_numpy(v) for k, v in weights_text.items()}
        )

        tips_text, torch_model = convert_torch_to_equinox(
            TextTransformerEncoder(**cfg, key=key),
            replace_cfg={
                "blocks.": "resblocks.",
                ".prenorm.": ".ln_1.",
                ".norm.": ".ln_2.",
                ".qkv.weight": ".in_proj_weight",
                ".qkv.bias": ".in_proj_bias",
                ".attn.proj.": ".attn.out_proj.",
                ".mlp.fc1.": ".mlp.c_fc.",
                ".mlp.fc2.": ".mlp.c_proj.",
            },
            strict=True,
            source="custom",
            torch_model=model_text,
            return_torch=True,
        )

        ids = rng.integers(0, 100, size=64)
        paddings = np.zeros_like(ids)
        with torch.no_grad():
            expected = torch_model(
                torch.from_numpy(ids)[None], torch.from_numpy(paddings)[None]
            )[0]
        del torch_model

        probe = partial(embed, ids=ids, paddings=paddings, key=key)
        outputs = probe(tips_text)
        errors = TOLERANCE.check(outputs, expected, name)

        save_converted(
            args.output_dir,
            name,
            tips_text,
            cfg,
            provenance={
                "upstream_repo": "google-deepmind/tips",
                "upstream_revision": args.upstream_revision,
                "checkpoint": CHECKPOINT_FILENAMES[name],
                "tokenizer_sha256": TOKENIZER_SHA256,
                "torch_version": torch.__version__,
                "validation": errors,
                "tolerance": asdict(TOLERANCE),
            },
            probe=probe,
            outputs=outputs,
            companion_files={TOKENIZER_FILENAME: args.tokenizer},
        )


if __name__ == "__main__":
    main()
