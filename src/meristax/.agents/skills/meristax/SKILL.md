---
name: meristax
description: Use when training, adapting, quantizing or exporting Meristax models, especially for feature shapes, frozen leaves, state or checkpoint mismatches.
---

Check the installed version and use the matching
[model guide](https://docs.rhizome-labs.com/libraries/meristax/index.md). For the release source, follow the version
index there.

- Most model calls take one example. Map the model across images with `jax.vmap`. Check the modality contract before
  mapping T0 forecasts, TabPFN tables or fused multimodal inputs. For deterministic inference pass `inference=True` and
  `key=None` where supported. Stateful layers also need the matching model state.
- For LibreYOLO26, use `meristax.vision.get_image_preprocessing_spec(variant).preprocess` on RGB images and
  `model.predict` for inference. Filter dense outputs by `valid`. Fine-tune raw outputs with `inference=False` and
  `detection_loss`. Convert with `with_batch_norm_state` before building the plan only when updating running statistics.
  Follow the [detection guide](https://docs.rhizome-labs.com/libraries/meristax/how-to/detection.md).
- Pass the image or AST spec's `to_dict()` to the corresponding Xylax builder for batched inputs. Use
  `DetectionTargets.from_instances` for dense labels. The AST checkpoint frontend differs from the original training
  recipe.
- Use `meristax.training.prepare_training` for fresh or adapted models. Install heads and adapters first. Inspect the
  report and optimize only `plan.trainable`. A stopped gradient alone leaves weights exposed to decay. Pass the frozen
  partition into compiled steps, outside donation. Rebuild the plan after replacing a head or changing quantizer roles.
- Preserve leaf paths, shapes and static settings when reconstructing a checkpoint. Use `from_pretrained_with_state` for
  stateful models. A mismatched-head override applies only to the head. See
  [checkpoint contracts](https://docs.rhizome-labs.com/libraries/meristax/how-to/checkpoints.md).
- For a quantized model, use `meristax.quantize.call_resolved` around the forward function. Compare reloaded artifacts
  on held-out records. Keep calibration, screening and confirmation identities disjoint. Follow
  [quantized recovery](https://docs.rhizome-labs.com/libraries/meristax/research/quantized-recovery.md) and its tested
  `examples/training/quantized_recovery.py`.

Use the `rhizome` skill for cross-library training, reproducible resume or issue preparation and its approval gates.
