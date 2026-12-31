# Checkpoints

`meristax.serialization` saves Equinox models as checkpoint directories, inspects them without reading weights, and
loads them back by tensor name, from a local directory or a Hugging Face Hub repository. Use it to checkpoint your own
models, to rebuild a model from its checkpoint alone, and to share models on the Hub. The pretrained factories use the
same loader; [pretrained models](../reference/pretrained.md) lists the published checkpoints.

## Checkpoint Layout

A checkpoint is a directory, the same for local saves and Hub repositories (or a component subfolder of one):

```text
<checkpoint>/
├── config.json                        # format, architecture, model_config, provenance, versions
├── model.safetensors                  # every array leaf, named by its PyTree path
│   # or, past max_shard_bytes (4 GiB by default):
├── model.safetensors.index.json       # which shard holds each tensor
├── model-00001-of-0000N.safetensors
└── state.safetensors                  # the eqx.nn.State of a stateful model
```

`config.json` is canonical JSON recording the format (`meristax.checkpoint`, version 1), the registered `architecture`
and its `modality`, the `variant`, the constructor arguments (`model_config`), an optional `input_spec` and
`provenance`, `has_state`, and the Meristax, JAX and Equinox versions that wrote it. Each tensor is named by
`meristax.core.paths.path_to_str` of its PyTree path (`blocks.0.attn.qkv.weight`), so loading matches leaves by name,
never by position. Any `safetensors` reader can open the weight files.

## Save a Model

`save_model(path, model, model_config, *, state=None, variant=None, provenance=None, input_spec=None, max_shard_bytes=4 GiB)`
writes the checkpoint directory and returns its `Path`. `model_config` holds the JSON constructor arguments that rebuild
the model from its registered class, which is what lets [`from_pretrained`](#rebuild-a-model-from-its-checkpoint)
construct it; `provenance` and `input_spec` are free-form JSON.

```python
import hashlib
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax
import meristax.vision.models as mxvm
from meristax.serialization import (
    CheckpointLimits,
    inspect_checkpoint,
    load_weights,
    save_model,
)

config = {
    "img_size": 32,
    "in_channels": 3,
    "dim": 32,
    "patch_size": 8,
    "num_heads": [2],
    "depths": [1],
    "num_classes": 10,
}
model = mxvm.VisionTransformer(**config, key=jr.PRNGKey(0))

path = save_model(Path("tiny_vit"), model, config, variant="tiny_vit")
print(sorted(item.name for item in path.iterdir()))  # ['config.json', 'model.safetensors']
```

- **What is stored:** every array leaf, in its own dtype (a `bfloat16` model reloads as `bfloat16`). Static fields,
  computed tables such as RoPE frequencies, and Python scalars such as `eqx.nn.Dropout.p` are configuration the
  constructor rebuilds, so they are not stored. Complex dtypes and typed PRNG keys raise `TypeError`; two leaves sharing
  one array, or an abstract leaf (an `eqx.filter_eval_shape` template), raise `ValueError`.
- **Determinism:** saves of the same model and metadata with the same Meristax, JAX and Equinox versions are
  byte-identical, so a file's SHA-256 identifies its weights.
- **Sharding:** weights larger than `max_shard_bytes` are split into `model-0000i-of-0000N.safetensors` shards with an
  index.
- **Overwriting:** `path` must be new, empty, or hold only the files of an earlier checkpoint, which are replaced
  atomically. A directory holding anything else (a README, a tokenizer) raises `ValueError` and is left untouched, so
  save companion files after the checkpoint.

```python
again = save_model(Path("tiny_vit_again"), model, config, variant="tiny_vit")
assert (again / "model.safetensors").read_bytes() == (path / "model.safetensors").read_bytes()
weights_sha256 = hashlib.sha256((path / "model.safetensors").read_bytes()).hexdigest()

sharded = save_model(Path("tiny_vit_sharded"), model, config, max_shard_bytes=64 * 1024)
print(sorted(item.name for item in sharded.iterdir()))
# ['config.json', 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors',
#  'model.safetensors.index.json']
```

## Rebuild a Model from Its Checkpoint

`meristax.from_pretrained(source, **config_overrides)` builds the class that `config.json` names with its recorded
`model_config`, updated by any keyword overrides, then loads the weights. The model is traced with
`eqx.filter_eval_shape`, so only the loaded weights are ever allocated. `source` is a local directory, a published
variant (`"dinov2_vits14_reg"`), or a Hub repository (`"org/name"`, with optional `subfolder=` and `revision=`).

```python
restored = meristax.from_pretrained(path)
image = jr.normal(jr.PRNGKey(2), (3, 32, 32))
assert jnp.allclose(restored(image, inference=True), model(image, inference=True))

# Overrides that keep every shape load as is.
wide_inputs = meristax.from_pretrained(path, dynamic_img_size=True)
print(wide_inputs(jr.normal(jr.PRNGKey(3), (3, 48, 48)), inference=True).shape)  # (10,)

# A resized head keeps its fresh initialization, drawn from key= (PRNGKey(42) by default).
five_classes = meristax.from_pretrained(path, num_classes=5, ignore_mismatched_head=True)
```

The class must be registered with `meristax.registry.register_model`, as every Meristax model is. Stateful checkpoints
load through `from_pretrained_with_state`, which returns `(model, state)` ([below](#stateful-models)).

## Load into Your Own Template

`load_weights(model, source=None, *, path=None, ...)` loads a checkpoint into a template you built, matching every leaf
to a stored tensor by name. Pass exactly one of `source` (as for `from_pretrained`) or `path` (a local directory, which
never reaches the network). Build the template with `eqx.filter_eval_shape` to allocate nothing but the loaded weights:

```python
template = eqx.filter_eval_shape(mxvm.VisionTransformer, **config, key=jr.PRNGKey(1))
half = load_weights(template, path=path, dtype=jnp.bfloat16, device=jax.devices("cpu")[0])
print(half.head.weight.dtype)  # bfloat16
```

| Argument                 | Effect                                                                                                                                                              |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dtype`                  | Cast floating leaves as they are placed; integer and boolean leaves keep their stored dtype                                                                         |
| `compute`                | `True` (default) reconstructs or validates checkpoint `"compute"` layers (`ComputeLinear`); `False` skips compute wrapping (zero `lignax` import on float payloads) |
| `device`                 | A `jax.Device` or `jax.sharding.Sharding` every leaf is placed on, else JAX's default device                                                                        |
| `strict=False`           | Skip, and log, tensors missing on either side; shapes of tensors on both sides must still match                                                                     |
| `ignore_mismatched_head` | Keep the template's own values for `head`-tagged leaves the checkpoint lacks or stores with another shape                                                           |
| `inference_mode`         | `True` (default) returns `eqx.nn.inference_mode(model)`; pass `False` to resume training                                                                            |
| `subfolder`, `revision`  | The component directory and the Hub branch, tag or commit of a Hub source                                                                                           |

Tensors stream one at a time from memory-mapped files straight to `device`, so loading a sharded checkpoint never holds
more than one shard on the host. Every mismatch is reported at once, before any tensor is read. With
`ignore_mismatched_head=True` a concrete template keeps its own head values; an abstract template has none to keep, so
use `from_pretrained` (or a factory's `pretrained=True`), which initializes them.

```python
five = mxvm.VisionTransformer(**config | {"num_classes": 5}, key=jr.PRNGKey(1))
five = load_weights(five, path=path, ignore_mismatched_head=True)
```

## Stateful Models

Models with `eqx.nn.StateIndex` leaves, such as `eqx.nn.BatchNorm` or a BatchNorm PMT decoder, save their state with
`state=`. It is written to `state.safetensors`, each array named by the path of its `StateIndex` in the model, so it
reloads into a template built in another process or wrapped in another module. Pass `state.substate(module)` to save
part of a larger stateful model.

```python
norm, norm_state = eqx.nn.make_with_state(eqx.nn.BatchNorm)(4, axis_name="batch", mode="batch")
norm_path = save_model(Path("norm"), norm, {}, state=norm_state)
norm, norm_state = load_weights(norm, path=norm_path, state=norm_state)
```

`save_model` requires `state=` exactly when the model has `StateIndex` leaves. `load_weights(..., state=template_state)`
returns `(model, state)`; a stateful checkpoint loaded without `state=` raises `ValueError` unless `ignore_state=True`.
`state=` must be an `eqx.nn.State`, as `eqx.nn.make_with_state` returns.

[LibreYOLO26](detection.md#libreyolo26-training) factories store running statistics in the model. If you converted it
with `with_batch_norm_state`, call `freeze_batch_norm(model, state)` to bind the updated statistics back into the
factory layout before saving for `from_pretrained`.

## Inspect a Checkpoint

`inspect_checkpoint(path, *, model=None, state=None, expected_model_config=None, limits=None)` validates a local
checkpoint without reading tensor payloads and returns a frozen `CheckpointInfo`. With `model=` (and `state=`) the
template's tensors must match the checkpoint's exactly, as for a strict load.

```python
info = inspect_checkpoint(path, model=model)
print(info.architecture, info.modality, info.variant)  # vit vision tiny_vit
print(info.weight_files, info.model_signature)
```

| Field                                         | Meaning                                                                                   |
| --------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `architecture`, `modality`                    | The registered model key that `from_pretrained` builds                                    |
| `variant`                                     | The variant name the checkpoint was saved as, if any                                      |
| `model_config`                                | The recorded constructor arguments                                                        |
| `input_spec`, `provenance`                    | The recorded free-form JSON                                                               |
| `has_state`                                   | Whether `state.safetensors` holds an `eqx.nn.State`                                       |
| `model_signature`                             | `sha256:` digest of the sorted tensor names and shapes (dtypes excluded)                  |
| `meristax_version`                            | The Meristax version that wrote it                                                        |
| `weight_files`, `total_weight_bytes`          | The weight files, and the on-disk size of the weight and state files together             |
| `quantization`                                | Optional `config.json["quantization"]` payload (`None` for float checkpoints)             |
| `compute_layer_count`, `compute_policy_count` | Count of persisted `ComputeLinear` layers and deduplicated compute policies (`0` if none) |

## Expected Digests and Configuration

Two arguments pin what a load accepts; a mismatch raises `ValueError`:

| Argument                | Checks                                                                                                      |
| ----------------------- | ----------------------------------------------------------------------------------------------------------- |
| `expected_sha256`       | SHA-256 of checkpoint files, keyed by file name; a string is that of `model.safetensors`. Hashed as read    |
| `expected_model_config` | Equality with the recorded `model_config`, compared as JSON; the error names the top-level keys that differ |

```python
verified = load_weights(
    template, path=path, expected_sha256=weights_sha256, expected_model_config=config
)

try:
    load_weights(template, path=path, expected_model_config=config | {"num_classes": 5})
except ValueError as error:
    print(error)  # tiny_vit model_config does not match expected_model_config at num_classes.
```

`expected_model_config` checks the recorded configuration, not the template: build the template from the configuration
you pass. `inspect_checkpoint` accepts it too.

## Hub Downloads and Verification

Hub files download through `huggingface_hub` into the Hugging Face cache, so `HF_HOME`, `HF_HUB_OFFLINE`, `HF_TOKEN` and
`HF_ENDPOINT` apply. Only the checkpoint files are fetched. A published variant, or its `RhizomeResearch/<name>`
repository without `revision=`, resolves to the commit this release pins, and each file must match its pinned SHA-256.
Any other repository is checked against the SHA-256 the Hub records for each file, and the file sizes it states are
checked against `limits` before anything is downloaded.

Every download is hashed in full and a `.sha256` record is kept beside it. `verify=` chooses how cached files are
checked again on later loads:

| Mode               | Cached files are...                                                                                        |
| ------------------ | ---------------------------------------------------------------------------------------------------------- |
| `"strict"`         | hashed in full as they are read, through the same handle, so the bytes loaded are the bytes verified       |
| `"fast"`           | trusted while their size and modification time match the `.sha256` record; headers are still fully checked |
| `"auto"` (default) | `"strict"` for checkpoints up to 1 GiB of weights, `"fast"` above                                          |

`verify=None` reads the `MERISTAX_VERIFY` environment variable (`auto`, `fast` or `strict`); an invalid value raises
before anything is downloaded. Local directories are hashed only against `expected_sha256`.

## Resource Limits

`CheckpointLimits` bounds what a reader may consume: file and metadata bytes, shard count, tensor count, rank,
dimensions, per-tensor bytes, and total array bytes. Every field must be a positive `int`; the defaults allow
checkpoints up to 64 GiB. Limits are checked against file sizes and `safetensors` headers before any tensor is read.
Pass tighter limits for checkpoints from sources you do not control:

```python
limits = CheckpointLimits(max_file_bytes=16 * 2**20, max_total_array_bytes=64 * 2**20)
model = load_weights(template, path=path, limits=limits)

try:
    load_weights(template, path=path, limits=CheckpointLimits(max_tensor_bytes=1024))
except ValueError as error:
    print(error)  # ... exceeds the per-tensor byte limit.
```

`load_weights`, `from_pretrained`, `inspect_checkpoint` and the factories all accept `limits=`.

## Share a Model on the Hub

`push_to_hub(repo_id, model, model_config, ...)` saves the checkpoint and uploads it in one commit, creating the
repository when missing, and returns the commit SHA. It takes the arguments of `save_model`, plus `subfolder=`,
`private=`, `token=` and `card_metadata=` (the model card front matter, such as `license` and `base_model`). The card
sets `library_name: meristax` and tags `jax`, `equinox`, `meristax` and the modality. The commit replaces the checkpoint
files already at its target folder and keeps every other file.

Confirm the destination and license before using `push_to_hub`. Retain the returned revision so verification loads the
exact artifact that was published.

The checkpoint is staged in a temporary directory; set `TMPDIR` to a disk-backed directory for large models when the
default one is in memory.

## Trust Model

Loading a checkpoint never executes code from it:

- `config.json` and the `safetensors` headers are bounded JSON, and tensors are raw bytes of an allowed real or boolean
  dtype read into your template's structure. Nothing is unpickled.
- The template decides what is loaded. Architecture, names, shapes and the state layout must match before any tensor is
  read, within the `CheckpointLimits` in force, and every header is re-checked at read time.
- Downloads are verified against a pinned or Hub-recorded SHA-256, and `"strict"` loads hash exactly the bytes they
  place.

What these checks cannot tell you is whether a checkpoint is the one you meant to load. Pass `expected_sha256` from a
source you trust, or a pinned `revision=`, when it comes from elsewhere.

## Quantized and Compute Checkpoints

An optional sorted `quantization.resident_packed` list names the token tables to retain as packed bytes after loading.
The checkpoint fingerprint includes this list. Omitting it preserves the original unpacked behavior. A convolution can
use a row layout such as `Encoding(..., row_ndim=3)` for OIHW storage while still loading as an unpacked kernel. Limits
always cover logical unpacked size. Storage layout, code values, scales, zero points and computation dtype are checked
independently.

Models holding unpacked `lignax.QArray` weights, eligible packed token tables, standalone activation quantizers
(`StaticQuantizer` and zero-leaf `DynamicQuantizer` inside `ActQuantized` or `AttentionActQuant`), and/or low-precision
hardware compute layers (`ComputeLinear`) save through the same `save_model` / `load_weights` / `from_pretrained` API
under `format_version = 1`. `config.json` gains a `"quantization"` object with symmetric optional `"weights"`
(`PlanManifest`), `"activations"`, and deduplicated `"compute"` sections plus a fingerprint (omitted on float
checkpoints, which stay byte-identical; weight-only checkpoints keep byte-identical fingerprints). Sub-byte
(`bits <= 4`) `QArray.values` pack into `uint8` lanes and sub-byte `zero_point` tensors (on both `QArray` and
`StaticQuantizer`) widen to `int8`/`uint8` one leaf at a time on the host.

- **Portable compute metadata:** `"compute"` persists only the mathematical `lignax.compute.Policy` recipes and target
  paths (`kind: "linear"`), never machine-local runtime settings (`backend`, `require_hardware`, `shard_axes`,
  `out_feature_axis`, `vmap_axes`) or bound ephemeral `quant_key` buffers (cleared automatically on save and load).
  Reconstructed `ComputeLinear` layers default to `backend="native", require_hardware=False` with zero probes at load
  time; chain `meristax.quantize.with_compute_backend(model, ...)` to enforce `require_hardware=True`, switch to
  `"emulated"`, or attach sharding.
- **Loading with `compute: bool = True`:**
  - `compute=True` (default): reconstructs `ComputeLinear` on plain templates, validates per-path `Policy` equality on
    pre-prepared compute templates, and verifies every frozen `QArray` weight against its compute `Policy`.
  - `compute=False`: skips `"compute"` reconstruction while still validating schema structure, `CheckpointLimits`,
    headers, and fingerprints with zero `lignax` imports on float-weight payloads (loading plain `eqx.nn.Linear` float
    or Design 03 `QArray` weights, or preserving an already-prepared compute template's layers).
- **Inspection without importing `lignax`:** `inspect_checkpoint` populates `compute_layer_count` and
  `compute_policy_count` directly from `config.json` without importing `lignax` (unless a pre-prepared `ComputeLinear`
  `model=` template is passed to verify per-path `Policy` equality).
- `inspect_checkpoint` reads metadata without inspecting code values. The loaders check the manifests, tensor headers
  and logical unpacked size against `CheckpointLimits` before allocating the weights, then validate padding bits and
  code bounds as they read the payloads. They reconstruct `ActQuantized`, `AttentionActQuant` and `ComputeLinear`
  containers automatically.
- Passing `dtype=` updates `QArray.compute_dtype` and casts unquantized float leaves while keeping quantized weight
  payloads/scales and `StaticQuantizer` scales/zero-points in their exact stored dtypes (`float32` / integer). When a
  loaded model contains active `ComputeLinear` layers, `dtype=` must be one of
  `{jnp.bfloat16, jnp.float16, jnp.float32}`.
- Passing `ignore_mismatched_head=True` unwraps or skips mismatched quantized or compute head projections and keeps a
  fresh float head while loading the backbone.
- `save_model` refuses `FakeQuantized` wrappers and unconverted `LearnedQuantizer` nodes (call `lignax.convert(model)`
  first), `_FixedCodes` training weights (call `meristax.quantize.freeze_codes(model)` first), pre-packed arrays outside
  supported embedding lookups, non-serializable custom `OperandQuantizer`s (call
  `meristax.quantize.strip_compute(model)` first to save a plain float checkpoint), and any quantized or compute model
  still holding PEFT wrappers (merge/strip or save adapter deltas with `meristax.training.save_delta`). Built-in
  `Provisional` presets (`mxfp4`, `nvfp4_four_over_six`, `nvfp4_quartet_ii`) are serializable for experimental runs,
  though their defaults and schemas track `lignax 0.x` evolution (see
  [stability policy](../reference/stability.md#explicitly-experimental-surface)).

`mxq.quantize_ptq` returns a report of how it quantized each weight and activation. Store it as `provenance`, and read
it back without loading any weights:

```python
import lignax

import meristax.quantize as mxq

images = jr.normal(jr.PRNGKey(4), (8, 3, 32, 32))  # use real images


def forward(model, images):
    return jax.vmap(lambda image: model(image, inference=True))(images)


weights = mxq.WeightPTQConfig(spec=lignax.presets.w4_per_channel, min_in_features=16)
quantized, report = mxq.quantize_ptq(model, forward, [(images,)], weights=weights)
quantized_path = save_model(
    Path("tiny_vit_w4"), quantized, config, provenance=report.to_provenance_dict()
)
print(inspect_checkpoint(quantized_path).provenance["stages_executed"])  # ['weights']


@eqx.filter_jit
def predict(model, images):
    return mxq.call_resolved(model, lambda m: forward(m, images))


reloaded = meristax.from_pretrained(quantized_path)
assert jnp.array_equal(predict(reloaded, images), predict(quantized, images))
```

See the [quantization guide](quantization.md#save-load-and-export) for published models, activation quantizers and
adapters, and [Calibration data](calibration.md) for real images.

### Measuring packed token tables

For an untied `eqx.nn.Embedding`, select its weight explicitly in a `lignax.QuantPlan` and use
`mxq.WeightPTQConfig(plan, method="rtn", packed_embeddings="rtn")`. Run inference through `mxq.call_resolved`. The table
stays packed until the requested rows have been gathered. Omitting `packed_embeddings` loads native codes from the same
packed tensor format.

[The checkpoint benchmark](../../benchmarks/packed_lookup.py) converts one synthetic BF16 table with 262,144 rows and
512 columns to signed INT4 with a separate FP32 scale for each row. Each column below uses three fresh Linux processes.
One converts and saves the table, one loads it into an abstract template and looks up 256 IDs, and one reloads it and
hashes its values for adapter compatibility. The benchmark checks the rows against the generating formula, including
repeated IDs, and checks equality of tensor payloads and adapter hashes. Checkpoint metadata differs because it includes
the residency policy.

| Measurement on one RTX 4080 with JAX 0.11.2 |           Packed |      Native INT4 |
| ------------------------------------------- | ---------------: | ---------------: |
| Checkpoint bytes including metadata         |       68,158,601 |       68,158,565 |
| Host array payload after loading            |           65 MiB |          129 MiB |
| Conversion / save                           |      218 / 73 ms |     185 / 178 ms |
| Peak GPU bytes through conversion           |          547 MiB |          547 MiB |
| Load including transfer                     |           102 ms |           132 ms |
| Peak host RSS growth during load            |          131 MiB |          323 MiB |
| Peak traced allocations during load         |        65.34 MiB |       193.28 MiB |
| Live GPU bytes after load                   |           66 MiB |           66 MiB |
| Lookup compilation / first call             | 41.1 ms / 471 µs | 29.1 ms / 443 µs |
| Warm lookup median                          |          16.8 µs |          18.9 µs |
| Adapter value hash                          |           1.05 s |           0.27 s |
| Peak traced allocations while hashing       |         1.29 MiB |       256.03 MiB |
| Peak GPU bytes through hashing              |           67 MiB |          130 MiB |

XLA already stored native INT4 in nibbles on this GPU. Both compiled lookups used 65 MiB of arguments excluding IDs and
reported zero temporary bytes. Only the native program contained a full floating-table shape in its compiler text. A
shape alone does not establish an allocation. Here packing saved host memory during load and hashing, with a slower
streaming hash. Compiling the final packing operations together reduced the conversion peak from 1,346 MiB with eager
packing to 547 MiB with the same tensor payload.

These are individual synchronized runs, except for the median over 50 warm calls. The OS file cache may be warm. RSS
includes mapped files and JAX. Traced peaks cover allocations visible to `tracemalloc`, which also adds timing overhead
to load and hashing. GPU values are JAX allocator statistics with preallocation disabled. The writer holds the original
BF16 table during conversion. Rerun on the intended backend with an existing disk-backed scratch directory. The script
removes its temporary checkpoints on exit.

The [packed lookup benchmark](../dev/qualification/benchmarks.md#measuring-packed-token-tables) uses the scratch
directory for table storage.

## Earlier Archive Formats

Meristax 3 reads only checkpoint directories. The `.tar.lz4` archives that Equimo and earlier Meristax versions wrote
(`metadata.json` beside a positional `weights.eqx`) are no longer read, and loading one raises an error saying so. The
published pretrained checkpoints were converted to the new format, so `pretrained=True` and `from_pretrained` need
nothing from you. Load your own archives with the release that wrote them, or train and save again with Meristax 3.

## Fine-Tuning Deltas and Bundles

`meristax.training` saves PEFT deltas and fine-tuning bundles in the same directory-plus-safetensors style
(`save_delta`, `load_delta`, `save_finetune_bundle`, `push_bundle_to_hub`), recording the base-model lineage; see
[fine-tuning serialization](training/serialization.md). Use `save_model` for complete models, including merged
fine-tuned models.
