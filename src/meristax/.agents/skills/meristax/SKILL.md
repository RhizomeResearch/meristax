---
name: meristax
description: Use when loading, adapting, quantizing or exporting Meristax models, especially for feature shapes, frozen leaves, state or checkpoint mismatches.
---

Check the installed version and use the matching
[model guide](https://docs.rhizome-labs.com/libraries/meristax/index.md). For the release source, follow the version
index there.

- Most model calls take one example. Map the model across images with `jax.vmap`. Check the modality contract before
  mapping T0 forecasts, TabPFN tables or fused multimodal inputs. For deterministic inference pass `inference=True` and
  `key=None` where supported. Stateful layers also need the matching model state.
- Build the adapted model before calling `prepare_finetune`. Inspect the plan's report and optimize only
  `plan.trainable`. A stopped gradient alone leaves weights exposed to decay. Pass the frozen partition into compiled
  steps, outside donation. Rebuild the plan after replacing a head or changing quantizer roles.
- Preserve leaf paths, shapes and static settings when reconstructing a checkpoint. Use `from_pretrained_with_state` for
  stateful models. A mismatched-head override applies only to the head. See
  [checkpoint contracts](https://docs.rhizome-labs.com/libraries/meristax/how-to/checkpoints.md).
- For a quantized model, use `meristax.quantize.call_resolved` around the forward function. Compare reloaded artifacts
  on held-out records. Keep calibration, screening and confirmation identities disjoint. Follow
  [quantized recovery](https://docs.rhizome-labs.com/libraries/meristax/research/quantized-recovery.md) and its tested
  `examples/finetuning/quantized_recovery.py`.

Use the `rhizome` skill for cross-library training, reproducible resume or issue preparation and its approval gates.
