"""Generate pinned raw-waveform AST preprocessing references."""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    if sys.path and Path(sys.path[0]).resolve() == script_dir:
        sys.path.pop(0)

import numpy as np

from meristax.audio import get_ast_preprocessing_spec

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "tests" / "data"
VARIANTS = (
    "ast_base_patch16_audioset_10_10_0_4593",
    "ast_base_patch16_speechcommands_v2_10_10_0_9812",
)


RESAMPLING_RATES = (8_000, 22_050, 44_100, 48_000)
TARGET_SAMPLE_RATE = 16_000


def deterministic_waveform(sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    return (
        0.35 * np.sin(2 * np.pi * 440 * time) + 0.15 * np.sin(2 * np.pi * 997 * time)
    ).astype(np.float32)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate AST preprocessing and end-to-end parity references."
    )
    parser.add_argument("variants", nargs="*", choices=VARIANTS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--resampling-reference",
        action="store_true",
        help="Generate tests/data/ast_resampling_reference.npz using TorchAudio.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.variants = args.variants or list(VARIANTS)
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def _generate_resampling_reference(output_dir: Path, *, dry_run: bool) -> None:
    path = output_dir / "ast_resampling_reference.npz"
    print(f"resampling_reference: rates={RESAMPLING_RATES} output={path}")
    if dry_run:
        return

    import torch
    import torchaudio

    arrays: dict[str, np.ndarray] = {}
    for sample_rate in RESAMPLING_RATES:
        waveform = deterministic_waveform(sample_rate)
        resampled = (
            torchaudio.functional.resample(
                torch.from_numpy(waveform),
                sample_rate,
                TARGET_SAMPLE_RATE,
                lowpass_filter_width=6,
                rolloff=0.99,
                resampling_method="sinc_interp_hann",
            )
            .numpy()
            .astype(np.float32, copy=False)
        )
        arrays[f"input_{sample_rate}"] = waveform
        arrays[f"resampled_{sample_rate}"] = resampled
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    print(
        f"Saved AST resampling reference to {path} (torchaudio {torchaudio.__version__})"
    )


def main(argv=None):
    args = parse_args(argv)
    if args.resampling_reference:
        _generate_resampling_reference(args.output_dir, dry_run=args.dry_run)
        return
    for variant in args.variants:
        spec = get_ast_preprocessing_spec(variant)
        path = args.output_dir / f"{variant}_raw_audio_reference.npz"
        print(
            f"{variant}: model={spec.checkpoint} revision={spec.checkpoint_revision} "
            f"output={path}"
        )
    if args.dry_run:
        return

    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    waveform = deterministic_waveform()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        spec = get_ast_preprocessing_spec(variant)
        extractor = ASTFeatureExtractor.from_pretrained(
            spec.checkpoint, revision=spec.checkpoint_revision
        )
        model = ASTForAudioClassification.from_pretrained(
            spec.checkpoint, revision=spec.checkpoint_revision
        ).eval()
        input_values = extractor(
            waveform, sampling_rate=spec.sample_rate, return_tensors="pt"
        ).input_values
        with torch.no_grad():
            features = model.audio_spectrogram_transformer(
                input_values=input_values
            ).last_hidden_state
            logits = model(input_values=input_values).logits
        path = args.output_dir / f"{variant}_raw_audio_reference.npz"
        np.savez(
            path,
            input_values=input_values[0].numpy().astype(np.float32),
            cls_token=features[0, 0].numpy().astype(np.float32),
            dist_token=features[0, 1].numpy().astype(np.float32),
            logits=logits[0].numpy().astype(np.float32),
        )
        print(f"Saved AST raw-audio reference to {path}")


if __name__ == "__main__":
    main()
