# Checkpoint-faithful AST waveform preprocessing

Meristax exposes raw-waveform preprocessing only for the two AST checkpoints whose upstream contracts and end-to-end
outputs are pinned in this repository. Preprocessing runs in pure NumPy (zero Torch, TorchAudio, or JAX dependency) and
ships with the base package.

## Authoritative contracts

The contracts come from `transformers.ASTFeatureExtractor` 5.13.1 and the `preprocessor_config.json` files at the exact
model revisions below.

| Meristax variant                                  | Upstream checkpoint and revision                                                   | Frames |       Mean | Standard deviation |
| ------------------------------------------------- | ---------------------------------------------------------------------------------- | -----: | ---------: | -----------------: |
| `ast_base_patch16_audioset_10_10_0_4593`          | `MIT/ast-finetuned-audioset-10-10-0.4593@f826b80d28226b62986cc218e5cec390b1096902` |   1024 | -4.2677393 |          4.5689974 |
| `ast_base_patch16_speechcommands_v2_10_10_0_9812` | `MIT/ast-finetuned-speech-commands-v2@315b0b847a3ca207e68b718503ad72066612eacd`    |    128 |  -6.845978 |          5.5654526 |

Both use normalized float32 audio at 16 kHz, 25 ms frames, a 10 ms hop, a 512-point FFT, Hanning windows, 128 Kaldi mel
bins from 20 Hz to Nyquist, 0.97 pre-emphasis, DC-offset removal, no dither, power spectra, and the natural logarithm.
Complete frames are retained from the start; excess frames are discarded at the end. Short inputs are zero-padded at the
end before applying `(fbank - mean) / (2 * std)`. `AudioPreprocessingSpec` records these settings, the resampler
settings, and checkpoint provenance as an immutable value.

Upstream requires callers to provide 16 kHz samples. Meristax's explicitly recorded resampling policy implements
deterministic polyphase `sinc_interp_hann` in pure NumPy (low-pass width 6, rolloff 0.99), verified against
`torchaudio.functional.resample` (`tests/data/ast_resampling_reference.npz`, `atol = 1e-4`). Channel-first arrays and
PCM WAV channels are averaged to mono. Array amplitudes outside `[-1, 1]`, empty arrays, non-finite samples, and
ambiguous dimensions are rejected.

## Reference boundaries

The [authors’ loader](https://github.com/YuanGongND/ast/blob/31088be8a3f6ef96416145c4b8d43c81f99eba7a/src/dataloader.py)
centers the full waveform before Kaldi extraction. Xylax preserves that step in its research presets. The two pinned
Transformers extractors remove DC per frame. The `ast-v1` contract selects that behavior and Hann-sinc resampling for
both the standalone and batched checkpoint paths. Resampling is an explicit input policy because the feature extractors
require 16 kHz audio. The [audio guide](../how-to/audio.md#prepare-ast-batches) covers layouts.

## Dependency decision

Pure-NumPy Hann-sinc resampling and Kaldi log-power fbank (per-frame DC removal, left-replicated pre-emphasis,
non-periodic Hanning window, 512-point FFT, 128 Kaldi mel bins from 20 Hz to Nyquist) eliminate the ~1.2 GiB
`torch`/`torchaudio` runtime extra across Python 3.12–3.14 while keeping both intermediate spectrogram parity and
end-to-end AST model parity within `5e-4` of the pinned upstream references. `transformers` remains solely in the
maintainer-only `reference` dependency group for fixture regeneration.

WAV decoding uses Python's standard library (`decode_pcm16_wav`, `mono_float32`, `resample_sinc_interp_hann`, reused by
`meristax.multimodal.preprocessing`) and deliberately supports only local, uncompressed 16-bit PCM. General codecs,
remote media, streaming, training augmentation, and automatic checkpoint discovery remain out of scope.

## Parity evidence and resource check

`models/audio_preprocessing.py` generates a license-neutral one-second mixture of 440 Hz and 997 Hz sine waves. It
records upstream filter-bank arrays, AST class/distillation features, and logits for both pinned revisions, plus
multi-rate resampling references (`--resampling-reference`). The fixture hashes and schemas live in
`tests/data/reference_provenance.json`.

Use the [audio parity commands](../dev/qualification/benchmarks.md#parity-evidence-and-resource-check) to regenerate the
fixtures into a separate directory for review.
