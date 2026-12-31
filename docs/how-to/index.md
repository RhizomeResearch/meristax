# How-to guides

## Choose a model and prepare its inputs

- [Vision](vision.md) covers image encoders, feature extraction and patch masking. Use [segmentation](segmentation.md)
  for semantic or panoptic outputs and [SAM 3.1](sam3.md) for prompts and tracking.
- [Object detection](detection.md) covers LibreYOLO26 inference and fine-tuning across five tasks.
- [Language](language.md) covers tokenization and text features. [Audio](audio.md) covers waveform and spectrogram
  inputs.
- [Multimodal](multimodal.md) covers fused towers, host preprocessing and collation.
- [Tabular](tabular.md) keeps context and query rows in one call. [Time series](timeseries.md) explains horizons,
  missing observations and known covariates.

## Adapt, store and serve

- [Training](training/index.md) maps methods to selectors, heads and optimizer integration.
  [Customization](customization.md) covers your own components.
- [Checkpoints](checkpoints.md) describes loading, validation and state. [Calibration](calibration.md) explains the data
  needed by each [quantization](quantization.md) method.
- [ONNX export](export.md) compares the exported graph against JAX and checks which operators the runtime executes.
