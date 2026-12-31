# meristax Blueprint

## System Overview

`meristax` is the installable package of a JAX/Equinox research library for multimodal models. The package root holds
the infrastructure that every modality shares: a modality-scoped model-class registry, an experimental model-variant
catalog, `safetensors` checkpoint directories with digest-pinned Hugging Face Hub downloads and resource limits, and
general model and visualization helpers. `__init__.py` defines `__version__` and lazily exports `from_pretrained` and
`from_pretrained_with_state` through module `__getattr__`, so `import meristax` imports neither JAX nor
`huggingface_hub`; everything else is imported from submodules (`meristax.serialization`, `meristax.vision.models`,
...).

The subpackages layer as follows:

- `core` is the shared base: layers with string-keyed registries, numerical kernels, PRNG helpers that allow key-free
  inference, the config-registry model factory, Deep Equilibrium layers, and parameter tags with the `buffer`/`tagged`
  field markers and the trainable and weight-decay masks built on them.
- `vision`, `language`, `audio`, `tabular`, `timeseries`, and `multimodal` are modalities. Each one builds models from
  `core` layers plus its own `layers` subpackage (`language` and `multimodal` have none and use `core` layers directly,
  `[language/models.py:TransformerEncoderStack]`), and registers them in the root registry under its modality name.
  `multimodal` hosts architectures where multiple modalities fuse inside one Equinox PyTree and keeps its host
  preprocessing (`multimodal/preprocessing.py`) lazy and JAX-free outside `multimodal/models/`.
- `training` operates on any of those models: trainable selection, PEFT wrappers, heads, merging, and delta
  serialization.
- `quantize` integrates with `lignax` (`>=0.3.0,<0.4.0`): Equinox-aware `weight_plan`, `activation_plan`,
  `explain_activations`, `prepare_activations`, `strip_activations`, streaming `calibrate_activations`, post-training
  quantization (`quantize_ptq`, or its stages `collect_input_stats`, `migrate_scales`, `score_sensitivity`,
  `quantize_weights`, `reconstruct_blocks`), local fitted-weight scoring (`score_fitted`), reloaded checkpoint
  comparisons (`compare_ptq`), per-layer rematerialized `call_resolved`, fixed-code tuning with `prepare_fixed_codes`
  and `freeze_codes`, QLoRA initialization with `apply_loftq` and `apply_cloq`, and low-precision hardware compute
  (`ComputeLinear`, `compute_plan`, `explain_compute`, `prepare_compute`, `strip_compute`, `with_compute_backend`,
  `bind_compute_keys`). Imported explicitly as `meristax.quantize` (`mxq`); `import meristax` and pure-float paths never
  import `lignax`.
- `onnx` is a lazy leaf subpackage (`meristax.onnx`, `mxonnx`) behind the `meristax[onnx]` extra providing offline
  profile validation (`validate_onnx_profile`), float and quantized ONNX export with >2 GiB external-data staging
  (`export_onnx`), and dual-pass ONNX Runtime verification with `Q/DQ` fusion telemetry (`verify_onnx`). Never imported
  by top-level `meristax`, `core`, `quantize`, or `serialization`.
- `conversion` ports PyTorch weights into Equinox models for the maintainer scripts in the repository's `models/`
  directory.

Pretrained loading always flows the same way: a modality factory calls `core/factory.py:build_model_variant` (or, for
multi-subfolder composite models such as `meristax.multimodal.models.embeddinggemma2`, opens every component header
first through `[serialization.py:_load_built_components]` to enforce combined `CheckpointLimits` before allocation).
That path accepts a variant only when `[_hub_manifest.json]` publishes it, traces the model with
`eqx.filter_eval_shape`, resolves variants only through `[_hub.py:pinned_source]` (never a local path), and reads the
files `[_hub.py:fetch_checkpoint]` puts in the Hugging Face cache. `models/hub_publish.py` (maintainer script, outside
the package) publishes staged checkpoints to the repositories `models/huggingface/repositories.toml` lists and is the
only writer of `_hub_manifest.json`.

## Local Interface & Invariants

### Interface

- `[__init__.py:__version__]`: the package version string. `save_model` records it as `meristax_version` in checkpoint
  metadata.
- `[registry.py:register_model]`: `register_model(name=None, force=False, modality=None)`, a class decorator that stores
  an `eqx.Module` subclass under a lowercased `(name, modality)` key. Every modality's model classes use it.
- `[registry.py:get_model_cls]`: `get_model_cls(cls, modality=None)` resolves a registry key to a class. Non-string
  values pass through unchanged.
- `[catalog.py:__all__]` (experimental): `MetadataStatus`, the frozen dataclasses `ModelInput`, `PretrainedWeights`,
  `ModelProvenance` and `ModelVariant` (each with `to_dict()`), `list_models(*, modality, family, pretrained)`,
  `model_info(key)` and `create_model(key, **kwargs)`. Variants come from the `_catalog_model_variants()` hooks of the
  modules listed in `[catalog.py:_CATALOG_PROVIDERS]` (ViT, LibreYOLO26, AST, TabPFN, T0).
- `[serialization.py:save_model]`:
  `save_model(path, model, model_config, *, state=None, variant=None, provenance=None, input_spec=None, max_shard_bytes=DEFAULT_MAX_SHARD_BYTES) -> Path`
  writes a checkpoint directory at exactly `path`: `config.json`, `model.safetensors` (or `model-0000i-of-0000N` shards
  past `max_shard_bytes` with `model.safetensors.index.json`) and, for models with `eqx.nn.StateIndex` leaves,
  `state.safetensors`. Every array leaf is stored under its path name (`[core/paths.py:named_arrays]`); static fields,
  computed tables and non-array leaves are configuration and are not stored. `state=` is required exactly when the model
  holds `StateIndex` leaves.
- `[serialization.py:load_weights]`:
  `load_weights(model, source=None, *, path=None, subfolder=None, revision=None, state=None, inference_mode=True, dtype=None, device=None, strict=True, ignore_mismatched_head=False, ignore_state=False, verify=None, expected_sha256=None, expected_model_config=None, limits=None, compute=True)`
  fills a model template (concrete or `eqx.filter_eval_shape`-traced) from a published variant, a Hub `org/name`
  repository or a local directory (`path=` forces a local one). It returns the model, or `(model, state)` when `state=`
  is given (typed by overloads), after `eqx.nn.inference_mode(model, inference_mode)`. Every option is checked before
  any fetch: the source, `verify`, `limits`, `dtype` (floating only; restricted to `{bfloat16, float16, float32}` on
  compute templates), `compute` (`bool` only), and `device` (`[serialization.py:_LoadOptions]`), `expected_model_config`
  (JSON only, `[serialization.py:_canonical_model_config]`) and `state=` (`[core/paths.py:require_state]`); the model,
  state and `expected_model_config` are then matched against the fetched documents and headers before any tensor is
  read. `expected_model_config` mismatches name the differing top-level keys
  (`[serialization.py:_require_model_config]`). Tensors are read one at a time into host buffers the read alone owns,
  placed with `jax.device_put(..., may_alias=True)`, cast to `dtype` only when floating, and each file is awaited before
  the next, so pending transfers stay within one shard (`[serialization.py:_Placement]`).
- `[serialization.py:from_pretrained]` and `[serialization.py:from_pretrained_with_state]`: build the registered
  `architecture` from `config.json`'s `model_config` (plus `**config_overrides`) under `eqx.filter_eval_shape`, then
  load into it with the same options as `load_weights` (including keyword-only `compute=True`); the second returns
  `(model, state)` for stateful checkpoints.
- `[serialization.py:inspect_checkpoint]`:
  `inspect_checkpoint(path, *, model=None, state=None, expected_model_config=None, limits=None) -> CheckpointInfo`
  validates a local directory's documents and headers (including optional weight, activation, and compute manifests,
  packed wire headers, and unpacked `CheckpointLimits`), and optionally a model and state against them, without reading
  tensors (importing `lignax` only when weight/activation sections are present or `model` already holds compute layers).
  `[serialization.py:CheckpointInfo]` reports `architecture`, `modality`, `variant`, `model_config`, `input_spec`,
  `provenance`, `has_state`, `model_signature`, `meristax_version`, `weight_files`, `total_weight_bytes` (the on-disk
  size of its weight and state files; `[serialization.py:_file_bytes]`), `quantization` (optional
  `config.json["quantization"]` payload, `None` for float checkpoints), `compute_layer_count` (default `0`), and
  `compute_policy_count` (default `0`).
- `[serialization.py:push_to_hub]`: saves with the `save_model` options into a `tempfile.TemporaryDirectory()` and
  uploads it through `[_hub.py:push_artifact_to_hub]` (root uploads also write the card from
  `[_hub.py:render_model_card]`); returns the commit SHA.
- `[serialization.py:DEFAULT_MAX_SHARD_BYTES]`: 4 GiB.
- `[utils.py]`: `normalize`, `make_divisible`, `make_2tuple`, `to_list`, `nearest_power_of_2_divisor`,
  `make_drop_path_schedule`, `pool_sd` (jitted token pooling), `count_params`, `cost_analysis`, `PCAVisualizer` and
  `plot_image_and_feature_map`. `[utils.py:normalize]`, `[utils.py:count_params]`, `[utils.py:cost_analysis]`,
  `[utils.py:PCAVisualizer]` and `[utils.py:plot_image_and_feature_map]` have no importers elsewhere in the package and
  are for direct use; modules across the package import the others.
- Private modules that other packages import:
  - `[_compute_serialization.py]` (downward-only, zero eager `lignax` import): holds `_ComputeEntry`, `_ComputeManifest`
    (with `.to_dict()` and pure-stdlib `.fingerprint()` omitting `lignax_version`), `extract_compute_manifest`,
    `validate_compute_manifest`, `validate_compute_headers`, and post-Pass B `validate_compute_qarray_compatibility`
    used exclusively by `serialization.py`.
  - `[_checkpoint_limits.py]` holds only `CheckpointLimits` (`max_file_bytes`, `max_shard_count`, `max_metadata_bytes`,
    `max_tensor_count`, `max_tensor_rank`, `max_tensor_dimension`, `max_tensor_bytes`, `max_total_array_bytes`),
    `DEFAULT_CHECKPOINT_LIMITS` and `resolve_limits`. `serialization.py`, `_safetensors.py`, `training/serialization.py`
    and `vision/pmt_checkpoint.py` use it.
  - `[_safetensors.py]`: `read_safetensors_header` (bounded, validates offsets tile the data section exactly),
    `read_tensors` (one handle, one tensor at a time, invoking `put(name, array)`; with `expected_digest` it hashes the
    whole file as it reads, so the bytes checked are the bytes used), `read_exact` (64-byte-aligned host buffers),
    `write_safetensors(path, tensors, metadata, *, digest=None)`, `_host_array` (non-caching accelerator-to-CPU host
    transfer through a disposable device leaf, supporting `.to_host_array()` writer proxies), `require_storable_dtype`,
    `plan_shards` (validates `max_shard_bytes`), `shard_name` and `tensor_bytes`. `serialization.py` and
    `training/serialization.py` use it.
  - `[_io.py]`: `sha256_file` (`hashlib.file_digest`), `read_verified`, `require_digest` (SHA-256, or a git blob SHA-1
    for small git-stored Hub files), `new_digest`, `validate_sha256`, `require_sha256`, the `.sha256` record helpers
    (`sha256_record_path`, `read_sha256_record`, `write_sha256_record`, `verify_cached_file`, which returns
    `"recorded"`, `"hashed"` or `None` for a stale file), `response_sha256` and `copy_response` for tokenizer `url=`
    downloads, `atomic_file`, `atomic_directory`, `canonical_json`, `unique_json_object`, `parse_json_object`,
    `parse_document` and `require_fields` (supporting `optional_fields`), `preview` and `require_replaceable`.
  - `[_hub.py]`: the checkpoint file names (`CHECKPOINT_CONFIG`, `CHECKPOINT_TENSORS`, `CHECKPOINT_INDEX`,
    `CHECKPOINT_STATE`, which `serialization.py` uses), `CHECKPOINT_PATTERNS` (the glob patterns of the only files
    fetched, overwritten by `save_model` or deleted by a push) and `CHECKPOINT_FILE`; `tensor_file_patterns`,
    `file_matcher` and `BUNDLE_PATTERNS` for `training/serialization.py`; `load_manifest`; `resolve_source` (in order:
    an existing local path, a published variant, a manifest repository and subfolder, any `org/name` repository);
    `pinned_source` for factories; `local_source`; `fetch_checkpoint(source, limits) -> FetchedCheckpoint`;
    `download_single_file` for tokenizers; `resolve_verify_mode` and `hashes_on_load`; `render_card`,
    `render_model_card` and `require_root_card`; `push_artifact_to_hub(repo_id, files, *, kind, digests=None, ...)` for
    checkpoints and bundles; `not_published` and `describe` for messages. `huggingface_hub` is imported lazily
    (`[_hub.py:_huggingface_hub]`).
  - `[_hub_manifest.json]`:
    `{schema_version, models: {variant: {repo_id, subfolder, revision, license, files: {path: sha256}, total_weight_bytes, ...}}, tokenizers: {name: {repo_id, revision, files}}}`,
    read by `catalog.py` (`PretrainedWeights.from_manifest`), `core/factory.py` (the allow-list) and
    `language/tokenizers.py`. `sentencepiece_tips` and `embeddinggemma2` each pin their own `text/tokenizer.json`. The
    three `embeddinggemma2_*` weight identifiers share the public `embeddinggemma2` factory.

### Invariants

- `[registry.py:register_model]` raises `TypeError` for a class that is not an `eqx.Module` subclass, and `ValueError`
  for an already registered `(name, modality)` pair unless `force=True`.
- `[registry.py:get_model_cls]` raises `ValueError` for an unknown key, for an unknown modality on that key, and for an
  ambiguous key when `modality=None` and several modalities share the name.
- `[registry.py:_SAFE_IDENTIFIER_RE]` allows only `[a-zA-Z0-9_-]` in registered names, which prevents path traversal and
  URL injection.
- `[catalog.py:_load_catalog]` raises `ValueError` on duplicate keys. `[catalog.py:_resolve_model]` accepts an exact key
  or a unique bare variant name, and otherwise raises `ValueError` with suggestions.
- Checkpoint format (`[serialization.py:_FORMAT]`, `[serialization.py:_FORMAT_VERSION]`,
  `[serialization.py:_CONFIG_FIELDS]`):
  - `config.json` is canonical JSON with the `_CONFIG_FIELDS` fields (format `meristax.checkpoint`, version 1) plus an
    optional `"quantization"` object
    (`{"schema_version": 1, "weights": ..., "activations": ..., "compute": ..., "fingerprint": ...}`, with at least one
    of `"weights"`, `"activations"`, or `"compute"`, omitted on float checkpoints and rejecting explicit `null` or
    unknown keys). For weights alone without `resident_packed`, `fingerprint == weights_manifest.fingerprint()`.
    Otherwise `[serialization.py:_quantization_fingerprint]` hashes the canonical JSON list of `[section, fingerprint]`
    pairs plus `["resident_packed", *paths]` when present, sorted by section. `has_state` is true exactly when
    `state.safetensors` exists and the model has `StateIndex` leaves.
  - compute manifests (`[_compute_serialization.py]`) persist deduplicated hardware-agnostic
    `{"schema_version": 1, "lignax_version": ..., "policies": {...}, "entries": {path: {"kind": "linear", "policy": pid}}}`
    (omitting machine-local `backend`, `require_hardware`, `shard_axes`, `out_feature_axis`, `vmap_axes`, and ephemeral
    `quant_key`—cleared at entry to `save_model` and `_match_model_template` via `core._quantize.clear_compute_keys`).
    Pre-save validation rejects PEFT wrappers, `ActQuantized` + compute path collisions, and non-serializable custom
    `OperandQuantizer`s (`TypeError` directing callers to `meristax.quantize.strip_compute`). Untrusted headers enforce
    `1 <= len(entries) <= limits.max_tensor_count`, `1 <= len(policies) <= len(entries)`, no dangling policies, 2-D
    weight presence at `<P>.weight` (with dtype in `{bfloat16, float16, float32}` on bare float weights), and no
    `"activations"`/`"compute"` path collision. For compute-only checkpoints, `compute=False` or `inspect_checkpoint`
    without a compute template avoids importing `lignax`. `Policy.from_dict()` runs only when `"compute"` is present and
    `load_compute=True`, before checking the fingerprint and shard headers.
  - `[serialization.py:_prepare_quantized_save]` records sorted `resident_packed` lookup paths in the authenticated
    quantization manifest. An absent list preserves unpacked restore. Validate logical allocation limits independently
    of the payload layout. OIHW row packing still restores an unpacked kernel. Check table aliases in the original
    template before substituting a QArray. `from_pretrained` checks inside the traced constructor, before abstract
    outputs can lose shared identity. Check the effective compute dtype of every retained packed embedding before
    reading payloads, including under `strict=False`.
  - quantized checkpoints pack sub-byte (`bits <= 4`) `QArray.values` into `uint8` lanes and widen sub-byte
    `QArray.zero_point` and `StaticQuantizer.zero_point` to `int8`/`uint8` one leaf at a time on host
    (`_PackedValuesProxy`, `_WidenedZeroPointProxy`) after checking concreteness and aliasing on the original arrays
    (`[serialization.py:_require_concrete_unaliased]`), verifying exact Meristax-to-Lignax key-path bijection, and
    rejecting active fixed-code tuning weights, `FakeQuantized`, `LearnedQuantizer`, packed arrays outside eligible
    embedding tables, 0-D sub-byte `QArray`, and any quantized model (`has_quantized_nodes`) holding `_is_peft_wrapper`
    submodules (`ValueError`). On inspect and load, `[serialization.py:_validate_quantization_headers]` validates
    weight, activation, and compute headers (including zero-tensor `DynamicQuantizer` entries), rejects stray headers
    under quantized paths, and enforces unpacked `CheckpointLimits` before reading tensor payloads; template
    reconstruction runs Pass A1 (`ActQuantized`) -> Pass A2 (`AttentionActQuant`) -> Pass A3
    (`ComputeLinear(backend="native", require_hardware=False)` reconstruction or per-path `Policy` validation on
    pre-prepared compute templates when `load_compute=True`, executing before the `bundle.weights is None` early return)
    -> Pass B (`QArray` weights) -> post-Pass B `validate_compute_qarray_compatibility` (whenever
    `has_compute_layers(template)` and `bundle.weights is not None`, even if `bundle.compute is None`). Under
    `ignore_mismatched_head=True`, mismatched top-level, composite, and compute heads keep the template's head (skipping
    pruned compute head entries); host decoding validates trailing pad bits and code bounds (including widened sub-byte
    `StaticQuantizer.zero_point`), unpacks into 64-byte-aligned host buffers, preserves exact stored `QArray` and
    `StaticQuantizer` leaf dtypes under `dtype=` (`skip_dtype_cast` and `exact_dtype_names`, updating
    `QArray.compute_dtype` via `lignax.with_compute_dtype`), validates compute-compatible `dtype` in
    `{bfloat16, float16, float32}`, and never imports `lignax` on pure-float checkpoints or float-weight compute
    checkpoints loaded with `compute=False`;
  - each weight file's `safetensors` metadata holds `format`, `format_version`, `model_signature` (`sha256:` over the
    sorted tensor names and shapes, not dtypes, so a bfloat16 copy keeps its signature; `[serialization.py:_signature]`
    over `[core/paths.py:named_arrays]`), `config_sha256` (binding it to its `config.json`) and `architecture`, plus
    `shard_index` (from 1) and `shard_count` for shards (`[serialization.py:_shard_numbering]`); loading checks every
    one of them (`[serialization.py:_check_weight_headers]`, `[serialization.py:_check_file_metadata]`), so a shard
    renamed out of order is refused; `state.safetensors` holds `state_signature` and `config_sha256`;
  - shards are `model-0000i-of-0000N.safetensors`, and the index lists exactly the tensors each holds;
  - writes are byte-identical for the same model and metadata: tensors are laid out widest item size first, then by
    name, so each is aligned to its item size, after an 8-byte-aligned header (`[_safetensors.py:write_safetensors]`),
    and shards are filled in name order (`[_safetensors.py:plan_shards]`);
  - a file path raises `FileNotFoundError` saying `.tar.lz4` archives of earlier versions are no longer read, and a
    directory without `config.json` raises `FileNotFoundError` (`[serialization.py:_open]`);
  - limits are checked against file sizes and headers before any tensor is read, and for repositories the manifest does
    not pin, against the sizes the Hub states before anything is downloaded (`[_hub.py:_check_sizes]`); header bytes and
    file size are re-checked when tensors are read;
  - `load_weights` matches tensors to the template by name: missing or unexpected names and shape mismatches raise
    unless `strict=False` (missing and unexpected names only) or `ignore_mismatched_head=True` (tensors tagged `head`
    keep the template's values; pruned quantized head entries keep all of their child tensors atomically)
    (`[serialization.py:_match]`, `[serialization.py:_match_model_template]`,
    `[serialization.py:_prepare_quantized_template]`); a supplied `state=` must be an `eqx.nn.State`
    (`[core/paths.py:_state_entries]` raises `TypeError`);
  - modules whose tables follow from static configuration declare `_has_computed_tables`; bundle, LoRA and PMT identity
    hashes cover their static fields through `[core/paths.py:computed_value_settings]`.
- Download trust (`[_hub.py:fetch_checkpoint]`, `[_hub.py:_download]`):
  - a published variant or manifest repository without `revision=` is fetched at the pinned 40-character commit and
    checked against the pinned SHA-256 of every file; any other Hub source, or an explicit `revision=`, is checked
    against the digests the Hub states (`[_hub.py:_hub_inventory]`), and a `.safetensors` file without an LFS SHA-256 is
    refused;
  - each `.safetensors` file is hashed in full on first download. A warm load can trust its `.sha256` record while size
    and mtime match. A stale file triggers one forced download. Always hash the replacement
    (`[_io.py:verify_cached_file]` with `force_hash=True`) because its size and mtime can match the old record. A
    mismatched digest raises `ValueError`. With `local_files_only=True`, the hosted test fixture gets
    `LocalEntryNotFoundError` for a stale file without retrying.
  - `verify=`/`MERISTAX_VERIFY` (`auto`, `fast`, `strict`; explicit argument first) decide whether a load hashes the
    bytes it reads again: `strict` always, `auto` up to `STRICT_VERIFY_MAX_BYTES` (1 GiB) of weights, `fast` never;
    files the same load just downloaded are not hashed twice (`[serialization.py:_open_source]`);
  - JSON documents are always read whole and checked against their digest; `expected_sha256` (a digest for
    `model.safetensors`, or a mapping by file name) adds digests, and names files the checkpoint lacks raise
    `ValueError`.
- `[_checkpoint_limits.py:CheckpointLimits]` fields must be positive `int`s. `[_safetensors.py:read_safetensors_header]`
  enforces metadata byte, tensor count, rank, dimension and per-tensor byte limits, accepts only the dtypes in
  `SAFETENSORS_DTYPES`, rejects duplicate JSON keys, and requires the tensor offsets to tile the data section exactly.
- `[_io.py:validate_sha256]` requires exactly 64 hex characters. `[_io.py:read_verified]` raises `ValueError` past
  `max_bytes`, so a `config.json` or weight index over `max_metadata_bytes` is refused.
- `[serialization.py:save_model]` refuses a path that exists and is not a directory, or a directory holding files other
  than checkpoint files (`[_io.py:require_replaceable]`); it refuses `state=` for a model without `StateIndex` leaves
  and requires it for one with them. Every stored array must be concrete (an `eqx.filter_eval_shape` leaf raises
  `ValueError`), held by one leaf only (`ValueError`), and of a dtype `safetensors` stores: complex dtypes and typed
  PRNG keys raise `TypeError`, the latter pointing to `jax.random.key_data`
  (`[serialization.py:_require_concrete_unaliased]`, `[serialization.py:_require_storable_dtypes]`,
  `[_safetensors.py:require_storable_dtype]`).
- `[serialization.py:push_to_hub]` and `training.push_bundle_to_hub` write a root card whose front matter sets
  `library_name: meristax` and the tags `jax`, `equinox`, `meristax`, the modality (plus `quantized` iff `weights` or
  `activations` is present under `config["quantization"]`; or the bundle's method), then `card_metadata`'s, without
  repeats (`[_hub.py:render_card]`, `[_hub.py:render_model_card]`); `render_model_card` inspects
  `config["quantization"]` without importing `lignax`, emitting direct `model(x)` serving snippets for self-resolving
  compute checkpoints (with `meristax.quantize.bind_compute_keys` when any raw policy contains stochastic rounding or
  RHT, plus `with_compute_backend(..., require_hardware=True)` and `compute=False`/`strip_compute` notes) and
  `meristax.quantize.call_resolved` for non-compute or hybrid quantized checkpoints; card arguments with `subfolder`
  raise `ValueError` (`[_hub.py:require_root_card]`).
- `[utils.py:count_params]` counts logical parameters via `meristax.core._quantize.logical_param_count` (so `QArray`,
  `FakeQuantized`, and `ComputeLinear` report logical weight counts, excluding `quant_key`), and
  `[utils.py:cost_analysis]` rejects packed `QArray`s, partitions quantized models as dynamic JIT inputs, binds compute
  keys via `meristax.core._quantize.bind_compute_keys`, and resolves unwrapped quantized weights via
  `meristax.core._quantize.resolve_unwrapped` (preserving compute layers and any existing resolution wrappers).
  `[utils.py:pool_sd]` raises `ValueError` for an unknown `pool_type`, and for `cls_patch_mean` without prefix tokens.
  `[utils.py:PCAVisualizer]` and `[utils.py:plot_image_and_feature_map]` raise `ImportError` without the `extras` extra.

### Side effects

- `[_hub.py:fetch_checkpoint]` and `[_hub.py:download_single_file]` download through `huggingface_hub.hf_hub_download`
  into the Hugging Face cache (`HF_HOME`, `HF_HUB_OFFLINE` and `HF_TOKEN` apply) and keep a JSON `.sha256` record
  (`{sha256, size, mtime_ns}`) beside each verified file, written by atomic same-directory replace
  (`[_io.py:write_sha256_record]`). `verify_cached_file` rewrites the record only when it is missing or stale, and warns
  if the cache is read-only. A file that no longer matches its pinned digest is downloaded again with
  `force_download=True`.
- `[serialization.py:save_model]` writes through `[_io.py:atomic_directory]`, a hidden temporary directory beside `path`
  committed with `os.replace`, replacing only a missing, empty or checkpoint-only directory.
- `[serialization.py:push_to_hub]` stages in `tempfile.TemporaryDirectory()` (honours `TMPDIR`), creates the repository
  when missing, and deletes stale checkpoint files at its target folder in the same commit; it refuses a folder that
  holds a fine-tuning bundle. `[_hub.py:push_artifact_to_hub]` lists the folder and runs that check before hashing any
  file or creating the repository, so a refused push creates nothing.
- `[serialization.py]` logs through `loguru`.
- `[registry.py:register_model]` mutates the global `_MODEL_REGISTRY`. `[registry.py:_import_builtin_models]`, called by
  `get_model_cls`, imports the modality `models` packages, which register their classes.
- `[catalog.py:_load_catalog]` and `[catalog.py:create_model]` import provider and factory modules dynamically, and
  `create_model(..., pretrained=True)` can download weights.
- `[utils.py:PCAVisualizer]` samples with the global NumPy RNG. `[utils.py:plot_image_and_feature_map]` writes a figure
  to `save_path`. `[utils.py:cost_analysis]` JIT-compiles the forward pass with a fixed `PRNGKey(42)`.

## Subdirectories & System Boundaries

The JAX-free image and AST resolvers expose `rgb-v1` and `ast-v1` dictionaries for Xylax workers. Host contracts use
`_preprocessing.py:fingerprint` for canonical JSON digests. Both packages remain independently installable. The required
[`test:preprocessing` job](../../docs/dev/testing.md#xylax-preprocessing) checks both contracts with Xylax 2.1+ and
cached AST weights on JAX 0.11.2 and 0.12.1. Packed token layouts stay in Meristax.

- core: [./core/EGM.md](./core/EGM.md) - shared layers with string-keyed registries (attention with XLA and opt-in cuDNN
  paths, rotary, FFNs, norms, drop-path, Mamba2), float32-safe softmax/cross-entropy, `inverse_sigmoid` and SSM kernels,
  PRNG mode helpers, the EMA update, `build_model_variant`, Deep Equilibrium layers, and parameter tags, field markers
  and masks.
- vision: [./vision/EGM.md](./vision/EGM.md) - registered image architectures (ViT family with DINOv2/v3, SigLIP2, TIPS,
  EUPE, LingBot and ViT-5 presets supporting opt-in NaFlex variable-aspect patch sequences, ConvNeXt with
  timm/DINOv3/EUPE presets, LibreYOLO26, EoMT, PMT, SAM 3.1, and others), JAX-free square image and NaFlex
  preprocessing, vision layers and registries, detection and query-segmentation losses, image loading, box and mask
  post-processing, PMT checkpoints, and the `vision.ops` operations (`roi_align`, `grid_sample`, `resize_bilinear`,
  `resize_bilinear_antialias`).
- language: [./language/EGM.md](./language/EGM.md) - `TextTransformerEncoder` with six named `tips_*_text` factories,
  `CausalTextTransformer` with its `sam31_text` factory, and JAX-free Rust `tokenizers` loaders (`load_tokenizer_json`,
  `SentencePieceTokenizer`, and `ClipBpeTokenizer`).
- audio: [./audio/EGM.md](./audio/EGM.md) - the Audio Spectrogram Transformer and its layers, plus pure-NumPy host-side
  WAV decoding, polyphase Hann-sinc resampling, and Kaldi fbank preprocessing.
- tabular: [./tabular/EGM.md](./tabular/EGM.md) - TabPFN v3 in-context classifier and regressor, and their layers.
- timeseries: [./timeseries/EGM.md](./timeseries/EGM.md) - the T0 patch-transformer quantile forecaster with its
  `predict` rollout adapter.
- multimodal: [./multimodal/EGM.md](./multimodal/EGM.md) - fused multimodal models (`EmbeddingGemma2` with selective
  modality loading and its vision/audio towers) and JAX-free host preprocessing (`EmbeddingGemma2Input`,
  `EmbeddingGemma2PreprocessingSpec`, prompts, NaFlex image/video, and HTK log-mel audio).
- training: [./training/EGM.md](./training/EGM.md) - training plans, `TargetSpec` selection, PEFT wrappers, heads and
  probes, recipes, regularization, calibration, model merging, and delta and bundle serialization.
- quantize: [./quantize/EGM.md](./quantize/EGM.md) - `lignax` weight, activation, and low-precision hardware compute
  planning (`weight_plan`, `activation_plan`, `explain_activations`, `prepare_activations`, `strip_activations`,
  `compute_plan`, `explain_compute`, `prepare_compute`, `strip_compute`, `with_compute_backend`, `bind_compute_keys`),
  streaming calibration (`calibrate_activations`), post-training quantization in one call (`quantize_ptq`,
  `explain_ptq`) or by stage (`collect_input_stats`, `migrate_scales`, `score_sensitivity`, `quantize_weights`,
  `reconstruct_blocks`), local fitted-weight scoring (`score_fitted`) and checkpoint comparison (`compare_ptq`),
  per-layer weight-rematerialized forward resolution (`call_resolved`), fixed-code tuning (`prepare_fixed_codes`,
  `freeze_codes`), and QLoRA initialization (`apply_loftq`, `apply_cloq`).
- onnx: [./onnx/EGM.md](./onnx/EGM.md) - lazy ONNX deployment profile validation (`validate_onnx_profile`), float and
  quantized ONNX export with >2 GiB external-data staging (`export_onnx`), and dual-pass ORT verification with `Q/DQ`
  fusion telemetry (`verify_onnx`).
- conversion: [./conversion/EGM.md](./conversion/EGM.md) - PyTorch-to-Equinox weight conversion helpers.

## Global Invariants

- Modules are unbatched: models and layers process one example, and callers batch with `jax.vmap`. The exception is
  `T0`: `__call__` takes `(variates, time)` arrays of flattened samples told apart by `group_ids`, and `predict` takes
  batched contexts (`[timeseries/models/t0.py:T0.__call__]`, `[timeseries/models/t0.py:T0.predict]`). See the
  per-package Invariants in [./core/layers/EGM.md](./core/layers/EGM.md) and
  [./vision/models/EGM.md](./vision/models/EGM.md).
- Forward and feature endpoints take `key=None` and split keys with `core/_prng.py:split_for_mode`, so they run without
  a key only under static `inference=True` ([./core/EGM.md](./core/EGM.md)). The exceptions are masked-attention
  EoMT/PMT ([./vision/models/EGM.md](./vision/models/EGM.md)), the vision convolution blocks that fall back to a fixed
  key through `default_key_for_mode` ([./vision/layers/EGM.md](./vision/layers/EGM.md)), the tabular attention blocks,
  which turn a `None` key into `None` subkeys (`[core/_prng.py:split_optional_key]`) and give their MLPs a fixed key
  (`[tabular/layers/mlp.py:_call_mlp]`), and PEFT prompt features on Meristax ViTs, which use a fixed model key when
  none is given (`[training/peft/prompts.py:_meristax_vit_features]`).
- Numerically sensitive operations (attention logits, softmax, norms, scan exponents, pooling accumulators) compute in
  at least float32 and cast back to the input dtype. Token attention uses `jax.nn.softmax`, while other softmaxes and
  the classification losses use `meristax.core.ops` ([./core/ops/EGM.md](./core/ops/EGM.md)).
- Arrays a module stores but never trains are declared `meristax.core.parameters.buffer()`, which keeps them out of the
  trainable and weight-decay masks; values that follow from static configuration (RoPE frequencies, coordinate tables)
  are computed, not stored ([./core/EGM.md](./core/EGM.md), [./vision/layers/EGM.md](./vision/layers/EGM.md)).
- Layers and models are resolved by lowercased string names through per-family registries built from
  `core/layers/_registry.py` (tabular has its own implementation, `[tabular/layers/registry.py:_register_module]` and
  `[tabular/layers/registry.py:_resolve_from_registry]`), and models through `[registry.py:register_model]`. Registering
  a duplicate name raises unless `force=True`.
- Pretrained weights load only through `[serialization.py:load_weights]` and `from_pretrained`, with digest pinning and
  `CheckpointLimits`; nothing is unpickled. `training` bundles and calibration artifacts use the same layout (a JSON
  document beside named `safetensors` files) and the same limit and I/O helpers
  ([./training/EGM.md](./training/EGM.md)).
- Tensor names are PyTree paths (`[core/paths.py:tensor_name]`), so renaming or reshaping an array leaf changes the
  checkpoint signature and breaks every published checkpoint of that model until it is re-converted and republished.

## Global Side Effects

- Network: Hugging Face repositories under `RhizomeResearch` at the commits `_hub_manifest.json` pins, for checkpoints
  (`[_hub.py:fetch_checkpoint]`) and published tokenizers (`[_hub.py:download_single_file]`). `from_pretrained` and
  `load_weights` also read any `org/name` repository, and `push_to_hub` and `training.push_bundle_to_hub` upload. The
  tokenizer `url=` reaches any host (lazy `httpx`, following redirects), and
  `[language/tokenizers.py:SentencePieceTokenizer.download]` accepts `http://`. `conversion` may also call `torch.hub`
  or `timm`.
- Disk: the Hugging Face cache (checkpoints, published tokenizers, and their `.sha256` records),
  `~/.cache/meristax/tokenizers/` for `url=` tokenizers, plus checkpoints and bundles written by `save_model`,
  `vision/pmt_checkpoint.py` and `training/serialization.py`.
- Import-time global state: importing the `models` and `layers` subpackages fills the layer registries and the root
  model registry. Modality package roots (`vision`, `language`, `audio`, `tabular`, `timeseries`, `multimodal`) register
  nothing and keep host preprocessing/tokenizers free of JAX and Equinox.
- Optional dependencies are imported lazily and raise `ImportError` that names the extra: `tokenizers`
  (`tokenizers>=1.0.0,<2`), `multimodal` (`meristax[tokenizers]`, Pillow), `extras` (Pillow, scikit-learn, matplotlib),
  `onnx` (`jax2onnx`, `onnx`, `onnx-ir` with CPU `onnxruntime` via jax2onnx), and `torch` (torch, timm).
- Cross-device collectives run over named axes. With `axis_name`, `reduce_query_losses` uses `psum` and `pmin` and
  `reduce_detection_losses` uses `psum`. During training, `ChannelBatchNorm` synchronizes moments with `psum` over
  `"batch"` by default. Its PMT subclass `ReferenceBatchNorm` defaults to `"pmt_batch"`.
  `[vision/query_training/_loss.py:reduce_query_losses]`,
  `[vision/detection_training/losses.py:reduce_detection_losses]`, `[vision/layers/batch_norm.py:ChannelBatchNorm]`,
  `[vision/models/pmd.py:ReferenceBatchNorm]`

## System Verification

- The wheel carries inline types (`py.typed`) and the [Meristax skill](.agents/skills/meristax/SKILL.md). Keep EGM files
  in the source tree only. After `uv build --clear --no-sources`, use `uv run pytest -n 0 -q tests/test_distribution.py`
  to check the installed [API map](../../docs/reference/api/index.md) and consumer types outside this tree. The
  standalone build and lock resolve Lignax from PyPI. The [release verifier](../../tests/doctor/verify_release.py)
  checks PAX tar headers before rebuilding the wheel from the source distribution.
- Run: `devenv shell -- uv run pytest -q`
- Focused root-module tests:
  `devenv shell -- uv run pytest tests/test_serialization.py tests/test_stateful_serialization.py tests/test_hub_manifest.py tests/test_registry.py tests/test_checkpoint_expectations.py tests/test_checkpoint_signature_stability.py tests/test_catalog.py tests/test_pretrained_coverage.py -q`
- Publishing (offline): `devenv shell -- uv run python models/hub_publish.py --staging <dir> --dry-run`
