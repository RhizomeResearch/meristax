# Model contracts

- [Batching and inference](../getting-started.md#unbatched-modules-and-jaxvmap) determine which axes a model consumes
  and when to pass a random key.
- [Trainable partitions](finetuning.md) explain why a frozen leaf must be absent from optimizer state.
  [Feature specifications](feature-specs.md) connect backbone endpoints to heads.
- [Precision](precision.md) and [losses](classification-losses.md) describe sensitive reductions and gradients.
- [Audio preprocessing](audio-preprocessing.md) records the filter-bank and resampling choices needed to reproduce a
  checkpoint.
