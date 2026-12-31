# meristax.vision.models.libreyolo26

## Overview

One registered `LibreYOLO26` architecture with five sizes and six checkpoint configurations per size. `presets.py`
defines the architecture and stochastic depth rates. The catalog and the JAX-free
`meristax.vision.get_image_preprocessing_spec` resolver share the factory inventory in `../../_libreyolo26.py`.

## Interface

- `LibreYOLO26(size="n", task="det", num_classes=None, *, key)` accepts sizes `n`, `s`, `m`, `l`, `xl` and tasks `det`,
  `obj365`, `seg`, `pose`, `obb`, `cls`. The forward pass expects an unbatched RGB image with height and width divisible
  by 32. Classification returns logits. Dense tasks return `RawPredictions` from `heads.py`.
- `decode` returns class probabilities or dense [candidates](../../detection/EGM.md). For dense tasks, `postprocess`
  selects and scores instances. `predict` runs the full stateless inference path. `features` and `intermediate_features`
  expose HGNetV2 maps before the neck and head.
- `model.py` uses [`CSPPAFPN`](../../layers/EGM.md) to map backbone features to three pyramid levels. `heads.py` selects
  the task towers, the `PrototypeHead` refinement and auxiliary supervision. Pose predicts only at strides 16 and 32.
  The coordinate classifier in `pose.py` uses shared `SkeletonAttention` for 17 joints and decodes up to 16 selected
  people at a time and skips fully padded tiles during inference. Segmentation shares prototypes at stride 4.
- The [user guide](../../../../../docs/how-to/detection.md) covers the public constructors and training state. The
  [conversion procedure](../../../../../docs/dev/qualification/libreyolo26.md) records independent upstream checks.

## Invariants

The serialized module stores unfused BatchNorm statistics and auxiliary training heads. Changing a field path breaks
published checkpoints. Mask and pose scores are refined after NMS. The OBB head combines quality before selection. The
`n`, `s` and `m` Objects365 backbones retain annealed bias buffers. For stateful fine-tuning, pass the updated forward
state to [`detection_loss`](../../detection_training/EGM.md) for pose normalization. Bind the latest state with
`freeze_batch_norm` before using `predict`.

## Verification

- `devenv shell -- uv run pytest tests/vision/test_libreyolo26.py tests/test_model_variant_inventory.py tests/test_catalog.py -n 0 -q`
- With the pinned files cached,
  `devenv shell -- uv run pytest tests/test_reference_parity.py -m reference_parity -k libreyolo26 -n 0 -q`.
