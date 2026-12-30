# Executable feature specifications

A `FeatureSpec` declares exactly which endpoint to call, how its output is laid out, which tokens to keep, and how to
pool and normalize them. It makes feature extraction reproducible instead of relying on class names and inferred
pooling. Pass it to `extract_features`, `FeatureExtractor`, `LinearProbe`, `make_linear_probe`,
`vision.make_dense_probe`, `prepare_training`, or `save_delta`.

## Extracting features

`extract_features(model, *args, feature_spec=...)` takes one unbatched example and forwards `*args` to the endpoint.
`FeatureExtractor` wraps the same call as a module, which `jax.vmap` batches:

```python
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.training as mxt
import meristax.vision.models as mxvm

key = jr.PRNGKey(0)
model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=10,
    key=key,
)
image = jr.normal(jr.PRNGKey(1), (3, 32, 32))  # one (C, H, W) image

final_cls = mxt.FeatureSpec(
    endpoint="forward_features",
    output_layout="BNC",
    token_selection="cls",
    pooling=None,
)
features = mxt.extract_features(model, image, feature_spec=final_cls)
print(features.shape)  # (32,)

extractor = mxt.FeatureExtractor(model, feature_spec=final_cls)
batch = jax.vmap(extractor)(jnp.stack([image, image]))
print(batch.shape)  # (2, 32)
```

When a spec is present it controls endpoint traversal, selection, pooling, normalization, and aggregation. `pool` may
stay at its default `"auto"` or name the same policy as the spec; a contradictory value raises `ValueError`. Without a
spec and under `pool="auto"`, `extract_features` first consults an optional `model.default_feature_spec()` method (used
by `EmbeddingGemma2` and its sub-towers so readout returns the pooled embedding rather than falling back to `<bos>`),
and otherwise falls back to heuristics: it calls the first of `forward_features`, `features`, or the model itself, and
infers pooling from the model's structure. Keep that route for third-party models without a declared contract.

## Common vision readouts

The positional arguments are `endpoint`, `output_layout`, `token_selection`, and `pooling`. `forward_features` of a
Meristax ViT publishes normalized tokens; patch selection drops the class and register prefix tokens:

```python
patch_mean = mxt.FeatureSpec("forward_features", "BNC", "patches", "mean_patch", normalize="l2")
cls_and_patch_mean = mxt.FeatureSpec("forward_features", "BNC", "all", "cls_patch_mean")
native = mxt.FeatureSpec("forward_features", "BNC", "all", "native")  # model.global_pool
patch_grid = mxt.FeatureSpec("forward_features", "BNC", "patches", None, return_metadata=True)

print(mxt.extract_features(model, image, feature_spec=patch_mean).shape)  # (32,)
print(mxt.extract_features(model, image, feature_spec=cls_and_patch_mean).shape)  # (64,)

result = mxt.extract_features(model, image, feature_spec=patch_grid)
print(result.features.shape, result.levels[0].grid_size)  # (16, 32) (4, 4)
```

`return_metadata=True` returns a `FeatureResult`. Its `features` member holds the usual array or tuple of arrays, and
`levels` holds one `FeatureLevelMetadata` per level with the layer index, width, prefix and suffix tokens, endpoint and
post normalization, positional configuration, input size, patch size and padding, and the row-major patch grid.

## Intermediate layers

`intermediate_features` endpoints take serialized `endpoint_options`, and `layer_aggregation` combines the returned
levels:

```python
per_level = mxt.FeatureSpec(
    "intermediate_features",
    "BNC",
    "all",
    None,
    layer_aggregation={"method": "separate"},
    endpoint_options={"indices": (0, 1), "apply_norm": True},
    return_metadata=True,
)
levels = mxt.extract_features(model, image, feature_spec=per_level)
print([level.shape for level in levels.features])  # [(21, 32), (21, 32)]

last_two_cls = mxt.FeatureSpec(
    "intermediate_features",
    "BNC",
    "cls",
    None,
    layer_aggregation={"method": "concat"},
    endpoint_options={"n_last_blocks": 2},
)
print(mxt.extract_features(model, image, feature_spec=last_two_cls).shape)  # (64,)
```

`apply_norm=True` applies the encoder's final normalization separately at each selected level. `normalize="l2"` or
`"standardize"` is a later feature operation, and the metadata records both stages independently.

## Padding masks and preprocessing fingerprints

Padded sequence models name their mask argument in `mask_field`—either a top-level argument name (`"padding_mask"`), a
forwarded keyword argument (`"attn_mask"`), or a dotted attribute path into a structured argument such as a `NamedTuple`
(`"inputs.attention_mask"`, `"x.valid_mask"` for `NaFlexImage`, including through `PromptedModel` wrappers). By default
`mask_polarity="padding"` treats nonzero/`True` entries as padding; set `mask_polarity="valid"` when `True` marks real
tokens (as in `EmbeddingGemma2Input.attention_mask` or `NaFlexImage.valid_mask`). `mask_field` works with `mean_token`,
`mean_patch`, `cls_patch_mean`, `mean_frame`, `last_token`, `attention`, and `token_selection="last_valid"`, and patch
selections/poolings accept either a full-sequence mask or a patch-only mask such as `"x.valid_mask"`. A
`preprocessing_fingerprint` binds the spec to one tokenizer or image pipeline; extraction then requires the same
`observed_preprocessing_fingerprint` (or a `model.preprocessing_fingerprint` attribute):

```python
from meristax.language.models import TextTransformerEncoder

text_model = TextTransformerEncoder(dim=32, mlp_ratio=2.0, depth=1, num_heads=2, vocab_size=100, key=key)
token_ids = jnp.array([5, 6, 7, 0, 0])
padding_mask = jnp.array([0.0, 0.0, 0.0, 1.0, 1.0])  # nonzero marks padding

text_spec = mxt.FeatureSpec(
    endpoint="features",
    output_layout="BTC",
    token_selection="all",
    pooling="mean_token",
    mask_field="padding_mask",
    preprocessing_fingerprint="sha256:tokenizer-v1",
)
sentence = mxt.extract_features(
    text_model,
    token_ids,
    padding_mask,
    feature_spec=text_spec,
    observed_preprocessing_fingerprint="sha256:tokenizer-v1",
)
print(sentence.shape)  # (32,)

try:
    mxt.extract_features(
        text_model,
        token_ids,
        padding_mask,
        feature_spec=text_spec,
        observed_preprocessing_fingerprint="sha256:tokenizer-v2",
    )
except ValueError as error:
    print(error)
```

## Field contract

- `endpoint` is an exact callable path. `features`, `forward_features`, and `__call__` select the corresponding native
  endpoint. Dotted attributes and integer tuple/list components are supported for directly callable layer paths. Missing
  or non-callable paths are errors; there is no endpoint inference when a spec is given.
- `output_layout` describes the endpoint array. Batched ranks and the corresponding one-example ranks are both accepted:
  `BNC`/`BTC` use sequence axis `N`/`T` and final feature axis `C`; `BCT` uses channel axis `C` and final time axis `T`;
  `BCHW` uses channel axis `C` and spatial axes `H,W`; `BC` is an already-read-out feature matrix. Rank and mask shapes
  are validated.
- `token_selection` supports `all`, `cls`, `patches`, `frames`, and `last_valid`. `cls` and `last_valid` produce a
  feature vector and therefore cannot be followed by another pool. `custom` is rejected because the schema cannot
  serialize a callback.
- `pooling` supports `None`/`none`, `native`, `cls`, `cls_patch_mean`, `global_avg`, `mean_token`, `mean_patch`,
  `mean_frame`, `attention`, `gem`, and `last_token`. `native` requires `model.global_pool` and runs that declared
  readout; `PromptedModel` exposes its base's `global_pool`, and the readout follows the prompt layout. `attention`
  draws a fresh random query from the `key` on every call and raises without one.
- `mask_field` names one endpoint argument or a dotted attribute path inside a structured argument (for example
  `"inputs.attention_mask"`). `mask_polarity` controls how that mask is interpreted: `"padding"` (the default) treats
  zero as valid and nonzero as padding, while `"valid"` treats nonzero as valid and zero as padding (`"valid"` requires
  a non-`None` `mask_field`). Its shape must equal the feature tensor with the feature axis removed. Masked mean and
  last-valid operations return a zero vector for an all-padding example, including under JIT. (Pooling modules and heads
  always use the valid-token convention: their `mask` marks valid tokens.)
- `exclude_prompt_tokens` controls whether patch selection and patch/native pooling omit declared prompt tokens. Base
  prefix and register tokens are always excluded from patch reductions.
- `normalize` applies `l2` or `standardize` across the feature axis only, computing in float32 and returning the
  endpoint dtype.
- `layer_aggregation` accepts `{"method": ...}` with `last`, `mean`, `concat`, or `separate`. It applies to a non-empty
  tuple/list returned by the endpoint before token selection and pooling; `separate` applies selection, pooling, and
  normalization to each level independently.
- `endpoint_options` serializes intermediate endpoint arguments: `indices`, `n_last_blocks`, and `apply_norm`. The layer
  selectors are mutually exclusive, and a runtime argument cannot override a serialized option.
- `preprocessing_fingerprint`, when set, must match `observed_preprocessing_fingerprint=` or
  `model.preprocessing_fingerprint`. Missing and mismatched values raise `ValueError`.

`BCHW` supports only `all` with no pooling, `global_avg`, or `gem`. `BC` supports only `all` with no pooling. Other
contradictory selection, pooling, mask, and aggregation combinations fail when the spec is constructed:

```python
try:
    mxt.FeatureSpec("forward_features", "BNC", "cls", "mean_patch")
except ValueError as error:
    print(error)  # cls already produces one feature vector
```

## Built-in contracts

Every built-in registered model family has a characterized explicit contract:

| Registry family                                                                              | Endpoint                | Layout | Selection and pooling                                                                                                           |
| -------------------------------------------------------------------------------------------- | ----------------------- | ------ | ------------------------------------------------------------------------------------------------------------------------------- |
| `vit`                                                                                        | `forward_features`      | `BNC`  | `cls` with no pool, or `patches` with `mean_patch` (add `mask_field="x.valid_mask"`, `mask_polarity="valid"` for `NaFlexImage`) |
| `ast`                                                                                        | `forward_features`      | `BNC`  | `frames` with `mean_frame`, or `all` with `native`                                                                              |
| `fastervit`, `partialformer`, `mlla`, `vssd`, `pmt`                                          | `features`              | `BNC`  | `all` with `global_avg`                                                                                                         |
| `eomt`                                                                                       | `features`              | `BNC`  | `all` with `global_avg` over the joint query and backbone tokens                                                                |
| `libreyolo26`                                                                                | `features`              | `BCHW` | `all` with `global_avg` over the stride-32 HGNetV2 feature map                                                                  |
| `attnet`, `convnext`, `iformer`, `lowformer`, `mobilenetv3`, `reduceformer`, `shvit`, `sam3` | `features`              | `BCHW` | `all` with `global_avg`                                                                                                         |
| `text_transformer_encoder`, `causal_text_transformer`                                        | `features`              | `BTC`  | `all` with `mean_token` and `mask_field="padding_mask"`                                                                         |
| `t0`                                                                                         | `features`              | `BNC`  | `all` with `mean_token`                                                                                                         |
| `tabpfn`                                                                                     | `__call__`              | `BC`   | `all` with no pooling                                                                                                           |
| `embeddinggemma2`                                                                            | `__call__`              | `BC`   | `all` with no pooling (or `features`, `BTC`, `mean_token`, `mask_field="inputs.attention_mask"`, `mask_polarity="valid"`)       |
| `embeddinggemma2_vision_tower`, `embeddinggemma2_audio_tower`                                | `__call__`              | `BTC`  | `all` with no pooling                                                                                                           |
| `deq`                                                                                        | `intermediate_features` | `BCHW` | `all` with `global_avg` and `layer_aggregation={"method": "last"}`                                                              |

The DEQ contract passes `n_last_blocks=1` because its `features` endpoint returns both the feature map and solver
diagnostics. TabPFN callers must keep `n_train` static when JIT-compiling, as for a direct model call. Named sizes and
pretrained variants share their family's contract; configurations without a class token, such as SigLIP-style ViTs,
support patch selection and reject `cls` selection.

Spatial token models publish `feature_metadata(*args, endpoint=..., endpoint_options=...)`, which returns the input,
patch, padding, grid, prefix and suffix token ordering, endpoint normalization, and positional configuration. Token
extraction rejects a spatial metadata request when this hook is absent. `BCHW` endpoints derive their grid from the
spatial axes. A patch grid is always row-major and is never recovered from the square root of a token count.
Prompt-tuned wrappers expose their own endpoint contract.

Third-party models without a stable contract can omit `feature_spec` and keep the heuristics. Once they publish a spec,
invalid declarations are not silently redirected to that fallback.

## Serialization

`FineTuneBundle.feature_spec` uses a versioned, strict codec. Version 2 stores endpoint options, metadata-return
behavior, and `mask_polarity` (omitted `mask_polarity` decodes as `"padding"` for backward compatibility); version 1
remains readable with those disabled. Pass `feature_spec=` to `save_delta` to store the executable contract and bind its
preprocessing fingerprint into bundle lineage (see [serialization](../how-to/training/serialization.md)). Unknown codec
versions, fields, layouts, selections, pools, normalizations, and aggregation values are rejected on load.
