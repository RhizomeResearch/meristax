# meristax.multimodal.models

## Overview

Auto-export registry entrypoint for pure-JAX multimodal models (documented alias `mxmm`). Imports every sibling model
module/package via `pkgutil.iter_modules` and re-exports their `__all__` symbols alongside `register_model` and
`get_model_cls`.

## Interface

- Re-exports `register_model` and `get_model_cls` from [../../registry.py] plus `__all__` of every sibling model package
  \[__init__.py\].
- Subpackages:
  - [embeddinggemma2](./embeddinggemma2/EGM.md): `EmbeddingGemma2`, `EmbeddingGemma2Input`, `embeddinggemma2`,
    `truncate_embeddings`, and registered component towers `embeddinggemma2_vision_tower` and
    `embeddinggemma2_audio_tower`.

## Invariants

- Importing `meristax.multimodal.models` registers every built-in multimodal model under `modality="multimodal"` in the
  global model registry; `meristax.registry._import_builtin_models` imports this package on demand for
  `modality in (None, "multimodal")` [../../registry.py:\_import_builtin_models].
- Never imports `meristax.finetune`, `meristax.quantize`, `meristax.vision`, `meristax.tabular`, `meristax.timeseries`,
  or `jax2onnx` at module import time.

## Side Effects

- Importing this package mutates `meristax.registry._MODEL_REGISTRY` by registering all multimodal model classes.

## Verification

- Run: `devenv shell -- uv run pytest tests/multimodal/ -q`
