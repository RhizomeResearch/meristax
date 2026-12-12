# Exporting to ONNX

Meristax models are pure JAX functions of their inputs, so [jax2onnx](https://github.com/enpasos/jax2onnx) can convert
an inference call to an ONNX graph that runs in [ONNX Runtime](https://onnxruntime.ai/) or any other ONNX backend. This
page shows how to export a feature extractor with a dynamic batch dimension, check it against JAX, and which model
families and options export. Use it when you deploy a backbone outside JAX.

jax2onnx and ONNX Runtime are not Meristax dependencies or extras; Meristax tests exports with them as development
dependencies. Install them next to Meristax (jax2onnx 0.19.0 or newer):

```bash
pip install jax2onnx onnxruntime
```

## Export a feature extractor

Export a function of arrays only: close over the model, call one endpoint with the Python value `inference=True`, and
batch with `jax.vmap`. A static `inference=True` keeps the graph free of PRNG operations, which ONNX cannot express, so
the call needs no key. A string in an input shape, such as `"B"`, makes that dimension dynamic in the ONNX graph.

```python docs-test:requires=jax2onnx,onnxruntime
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import onnxruntime as ort
from jax2onnx import to_onnx

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from meristax.core.layers import with_attention_implementation

model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=0,
    key=jr.PRNGKey(0),
)


def extract(images):  # (B, 3, 32, 32) -> (B, tokens, dim)
    return jax.vmap(lambda image: model.features(image, inference=True))(images)


onnx_model = to_onnx(
    extract,
    inputs=[("B", 3, 32, 32)],
    opset=18,
    input_names=["images"],
    output_names=["features"],
)
with open("vit_features.onnx", "wb") as file:
    file.write(onnx_model.SerializeToString())
```

`to_onnx` returns an `onnx.ModelProto`; `return_mode="file", output_path=...` writes the file directly instead.

## Check the export against JAX

Run the graph in ONNX Runtime on the CPU and compare it with the JAX function on the same inputs, at more than one batch
size to exercise the dynamic dimension. Float32 outputs agree to about `1e-6`; compare with a tolerance rather than
exactly.

```python docs-test:requires=jax2onnx,onnxruntime
session = ort.InferenceSession("vit_features.onnx", providers=["CPUExecutionProvider"])

for batch_size in (1, 4):
    images = np.asarray(jr.normal(jr.PRNGKey(batch_size), (batch_size, 3, 32, 32)))
    (actual,) = session.run(["features"], {"images": images})
    expected = np.asarray(extract(jnp.asarray(images)))
    assert actual.shape == (batch_size, 1 + 4 + 16, 32)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
```

## Export an embedding with a feature specification

To export a pooled embedding rather than raw tokens, wrap `mxft.extract_features` with a `FeatureSpec`. The spec fixes
the endpoint, token selection and pooling, so the exported graph matches what your training code extracted (see
[Feature specifications](finetuning/feature_specs.md)):

```python docs-test:requires=jax2onnx,onnxruntime
spec = mxft.FeatureSpec(
    endpoint="forward_features",
    output_layout="BNC",
    token_selection="cls",
    pooling=None,
)


def embed(images):  # (B, 3, 32, 32) -> (B, dim)
    return jax.vmap(lambda image: mxft.extract_features(model, image, feature_spec=spec, inference=True))(images)


onnx_model = to_onnx(embed, inputs=[("B", 3, 32, 32)], opset=18, input_names=["images"], output_names=["embedding"])
session = ort.InferenceSession(onnx_model.SerializeToString(), providers=["CPUExecutionProvider"])
images = np.asarray(jr.normal(jr.PRNGKey(5), (3, 3, 32, 32)))
(embedding,) = session.run(["embedding"], {"images": images})
np.testing.assert_allclose(embedding, np.asarray(embed(jnp.asarray(images))), rtol=1e-4, atol=1e-5)
```

## Attention implementation

`with_attention_implementation(model, "cudnn")` switches attention to NVIDIA cuDNN's fused kernel, which jax2onnx cannot
export. Switch a model back to the default XLA implementation before exporting it; parameters do not change:

```python docs-test:requires=jax2onnx,onnxruntime
exportable = with_attention_implementation(model, "xla")
onnx_model = to_onnx(
    lambda images: jax.vmap(lambda image: exportable.features(image, inference=True))(images),
    inputs=[("B", 3, 32, 32)],
    opset=18,
)
```

See [Performance](performance.md) for when the cuDNN kernel helps.

## Model coverage

The test suite (`tests/interop/test_onnx_export.py`) exports a tiny instance of every registered model family through
`mxft.extract_features`, batched with `jax.vmap`, and checks ONNX Runtime outputs against JAX with `rtol=1e-4` and
`atol=1e-5`:

| Modality    | Families                                                                                                                                                                |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Vision      | `vit`, `convnext`, `deq`, `attnet`, `fastervit`, `iformer`, `lowformer`, `mlla`, `mobilenetv3`, `partialformer`, `reduceformer`, `shvit`, `vssd`, `eomt`, `pmt`, `sam3` |
| Language    | `text_transformer_encoder`, `causal_text_transformer`                                                                                                                   |
| Audio       | `ast`                                                                                                                                                                   |
| Multimodal  | `embeddinggemma2`, `embeddinggemma2_vision_tower`, `embeddinggemma2_audio_tower`                                                                                        |
| Tabular     | `tabpfn`                                                                                                                                                                |
| Time series | `t0`                                                                                                                                                                    |

MLLA, batched PartialFormer, SAM 3.1, and the `RoPE` and Swin position-embedding tables need jax2onnx 0.19.0 or newer;
earlier releases fail inside jax2onnx ([enpasos/jax2onnx#291](https://github.com/enpasos/jax2onnx/issues/291)).

Limits to keep in mind:

- The tests cover feature endpoints, not segmentation predictions: EoMT's joint tokens with masked attention off and
  PMT's frozen encoder features. Masked attention draws random masks and needs a key, so to export class and mask logits
  use a mask-free model (`masked_attention=False`, or `mask_free_eomt` / `mask_free_pmt` after training; see
  [Segmentation](segmentation.md)).
- A ViT built with `dynamic_img_size=True` exports at any size that is a multiple of the patch size, including RoPE-only
  backbones (DINOv3, EUPE, LingBot-Vision). A learned absolute position embedding (DINOv2, SigLIP2, TIPS, ViT-5, plain
  ViT) is resampled with `jax.image.scale_and_translate`, which jax2onnx lowers to dense weight contractions rather than
  an ONNX `Resize`.
- Other `jax.image.resize` calls, such as those in your own heads, depend on the method. With jax2onnx 0.19 and ONNX
  Runtime 1.28, `nearest`, `linear` and `cubic` go through an ONNX `Resize`, which is correct only for `nearest`, and
  for `linear` with `antialias=False`. `cubic` on an input that is not 2-D or 4-D fails in ONNX Runtime at run time. On
  4-D NCHW input it runs, but border values differ from JAX by up to about 0.1 because jax2onnx omits
  `exclude_outside=1`, so do not reshape to NCHW to get around the error. Any `antialias=True` linear or cubic resize
  (the `jax.image.resize` default) fails at export with `NotImplementedError`, even when upsampling. The SAM 3 tracker's
  `MemoryEncoder`, which upsamples masks with antialiased bilinear, is affected. `cubic-pytorch` and `area` (with or
  without antialias) export as an exact dense `MatMul` while the input's element count times the output's element count
  stays at or below 1e6. Above that, `cubic-pytorch` falls back to a cubic `Resize` and fails like `cubic`, and `area`
  fails at export. `lanczos3` and `lanczos5` do not export. A fix is merged in jax2onnx and applies once a jax2onnx
  release includes it.
- Training-mode calls (`inference=False`) and traced `inference` values do not export, because they stage PRNG
  operations.

## Export EmbeddingGemma 2 modularly

A full `float32` `EmbeddingGemma2` graph (~2.77 GiB) exceeds protobuf's 2 GiB single-file limit, and opset-18 `Conv`
does not support `bfloat16`. Export `EmbeddingGemma2` in `float32` with `implementation="xla"` as three modular seams—
`encode_vision`, `encode_audio`, and `encode_with_embeds` (or `encode_text` alone for text-only deployments)—so each
`.onnx` graph stays under 2 GiB and runs in ONNX Runtime without host-side splicing code:

```python docs-test:requires=jax2onnx,onnxruntime
import meristax.multimodal.models as mxmm

eg2 = mxmm.EmbeddingGemma2(
    text_config={
        "vocab_size": 64,
        "dim": 16,
        "embedding_dim": 16,
        "intermediate_size": 32,
        "depth": 2,
        "num_heads": 2,
        "sliding_num_kv_heads": 1,
        "sliding_head_dim": 8,
        "full_num_kv_heads": 1,
        "full_head_dim": 8,
        "sliding_window": 4,
        "ple_dim": 8,
        "mrl_dims": (8, 16),
        "sliding_window_block_size": 4,
        "full_attention_chunk_size": 4,
    },
    vision_config=None,
    audio_config=None,
    key=jr.PRNGKey(7),
)


def encode_text_batch(input_ids, attention_mask):
    return jax.vmap(lambda ids, m: eg2.encode_text(ids, m, truncate_dim=8, inference=True))(input_ids, attention_mask)


eg2_onnx = to_onnx(
    encode_text_batch,
    inputs=[jax.ShapeDtypeStruct((1, 8), jnp.int32), jax.ShapeDtypeStruct((1, 8), jnp.bool_)],
    opset=18,
    input_names=["input_ids", "attention_mask"],
    output_names=["embeddings"],
)
eg2_session = ort.InferenceSession(eg2_onnx.SerializeToString(), providers=["CPUExecutionProvider"])
sample_ids = np.array([[2, 4, 5, 6, 1, 0, 0, 0]], dtype=np.int32)
sample_mask = np.array([[True, True, True, True, True, False, False, False]], dtype=bool)
(eg2_actual,) = eg2_session.run(["embeddings"], {"input_ids": sample_ids, "attention_mask": sample_mask})
np.testing.assert_allclose(
    eg2_actual, np.asarray(encode_text_batch(jnp.asarray(sample_ids), jnp.asarray(sample_mask))), atol=1e-4, rtol=0.0
)
```

For full pretrained checkpoints, use the maintainer CLI
(`models/export_embeddinggemma2_onnx.py --output-dir ... --verify-ort`), which validates against `"cudnn"` or quantized
leaves, writes external data automatically if a custom graph exceeds 2 GiB, and checks ORT CPU parity within
`atol = 1e-4`.

For how the test inventory is organized, see [Testing](testing.md).
