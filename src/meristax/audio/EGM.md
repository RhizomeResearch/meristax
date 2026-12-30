# meristax.audio

## Overview

Audio modality: AST models and layers that operate on log-mel spectrograms, plus pure-NumPy CPU audio helpers that
decode 16-bit PCM WAV files, resample waveforms via polyphase Hann-sinc interpolation, and compute Kaldi log-mel filter
bank spectrograms without `torch` or `torchaudio`. The package root exports only the four AST preprocessing symbols;
shared WAV/resampling primitives live in `meristax.audio.io`, and models and layers are imported from their subpackages.

## Interface

- `AudioPreprocessingSpec` \[io.py:AudioPreprocessingSpec\]: frozen, slotted dataclass recording the full upstream
  preprocessing contract (checkpoint and revision, sample rate, resampler, Kaldi fbank options, normalization, crop/pad
  policy). `to_dict()` and `from_dict()` exchange the versioned `ast-v1` checkpoint contract with Xylax. `fingerprint()`
  includes the extractor settings, revision and resampling policy.
- `get_ast_preprocessing_spec(variant) -> AudioPreprocessingSpec` \[io.py:get_ast_preprocessing_spec\]: returns the
  pinned spec for `ast_base_patch16_audioset_10_10_0_4593` or `ast_base_patch16_speechcommands_v2_10_10_0_9812`
  [io.py:\_AST_PREPROCESSING_SPECS]; any other name raises `ValueError`.
- `preprocess_ast_waveform(waveform, sampling_rate, *, spec) -> np.ndarray` \[io.py:preprocess_ast_waveform\]: mono
  `(samples,)` or channel-first `(channels, samples)` float waveform to a `(spec.max_frames, spec.num_mel_bins)` float32
  NumPy array.
- `load_ast_wav(path, *, spec) -> np.ndarray` \[io.py:load_ast_wav\]: decodes an uncompressed 16-bit PCM WAV and calls
  `preprocess_ast_waveform`.
- Shared host primitives in `meristax.audio.io` (not re-exported on `meristax.audio`):
  - `decode_pcm16_wav(path) -> (waveform, sampling_rate)` [io.py:decode_pcm16_wav].
  - `mono_float32(waveform) -> np.ndarray` [io.py:mono_float32].
  - `resample_sinc_interp_hann(waveform, orig_freq, new_freq, *, lowpass_filter_width=6, rolloff=0.99) -> np.ndarray`
    [io.py:resample_sinc_interp_hann].
- Subpackages:
  - [layers](./layers/EGM.md): `SpectrogramPatchEmbedding` and audio layer/patch registries.
  - [models](./models/EGM.md): `AudioSpectrogramTransformer` (model `"ast"`) and its variant factories.

## Invariants

- `AudioPreprocessingSpec.__post_init__` raises `ValueError` unless all of these hold: non-empty `variant`, `checkpoint`
  and `checkpoint_revision`; positive `sample_rate`, `resampling_lowpass_filter_width`, `frame_length_ms`,
  `frame_shift_ms`, `max_frames`, `normalization_std` and `normalization_scale`; `resampling_rolloff` in `(0, 1]`;
  `mean_to_mono` channels, `float32_unit_range` amplitudes, `sinc_interp_hann` resampling, Hanning window, `snip_edges`
  set, zero dither; `round_to_power_of_two` set and `fft_length` equal to the next power of two covering one frame;
  `low_frequency_hz` in `[0, Nyquist)` and `high_frequency_hz` at most Nyquist; `num_mel_bins > 3`; Kaldi mel scale with
  natural log; log-power fbanks without an energy bin (`use_log_fbank` and `use_power` set, `use_energy` unset);
  normalization `after_crop_pad`; `truncate_end` / `pad_end`; and a finite `padding_value`
  \[io.py:AudioPreprocessingSpec.__post_init__\].
- `resample_sinc_interp_hann` validates positive non-`bool` `int` frequencies and `lowpass_filter_width`,
  `0 < rolloff <= 1`, and 1D/2D waveforms; returns `(*shape[:-1], 0)` on empty time axes, a float32 copy when
  `orig_freq == new_freq`, and exact output length `ceil(new_freq * orig_len / orig_freq)` otherwise. Each fractional
  delay uses one Hann-sinc kernel over a strided window view, including the final partial cycle
  [io.py:resample_sinc_interp_hann].
- Pure-NumPy Kaldi log-power fbank applies `snip_edges=True` framing, per-frame `remove_dc_offset` (honoring
  `subtract_mean` separately), Kaldi left-replicated pre-emphasis, non-periodic Hann window, Kaldi mel scale
  `1127 * ln(1 + f / 700)`, and `np.finfo(np.float32).eps` log floor. Crop to `max_frames` before the FFT unless
  `subtract_mean` needs the full utterance [io.py:\_kaldi_fbank].
- Waveforms must be 1D or 2D and non-empty. Multi-channel input is averaged to mono in float32, and the finiteness and
  `[-1, 1]` checks apply to that mono mix [io.py:mono_float32].
- WAV input must be uncompressed with 2-byte samples scaled by `1 / 32768`; `wave.Error` and `EOFError` convert to
  actionable `ValueError`s naming uncompressed 16-bit PCM WAV [io.py:decode_pcm16_wav].
- Preprocessing is a pure-NumPy host boundary with zero JAX, PyTorch, or TorchAudio imports
  [io.py:preprocess_ast_waveform].

## Side Effects

- `load_ast_wav` and `decode_pcm16_wav` read a local file from disk [io.py:decode_pcm16_wav].
- Importing `audio.layers` and `audio.models` mutates module-level registries (see child contracts).

## Verification

- Run:
  `devenv shell -- uv run pytest tests/audio/test_io.py tests/audio/test_preprocessing_parity.py tests/audio/test_ast.py tests/audio/test_patch.py -q`
