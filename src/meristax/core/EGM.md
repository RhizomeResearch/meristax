# meristax.core

## Overview

This is the code that every modality shares. The direct files provide:

- PRNG helpers that make inference possible without a key;
- an EMA parameter update;
- semantic tags for parameter paths, buffer and tag field markers, and the trainability and weight-decay masks built
  from them;
- lazy quantization inspection, ownership, logical parameter counting, and hashing helpers shared across `core`,
  `vision`, `finetune`, `serialization`, and `quantize` without importing `lignax` on pure-float paths;
- a config-registry model factory that can also load pretrained weights;
- PyTree path naming shared by checkpoints, fine-tuning bundles and selectors, and the binding of `eqx.nn.State` to
  `StateIndex` paths;
- validation of the indices used to select intermediate features.

The subdirectories hold the shared layers, the numerical kernels and the Deep Equilibrium layers. The vision, language,
audio, tabular, timeseries, and multimodal packages build on `core`; only `vision`'s `DEQ` uses the Deep Equilibrium
layers.

## Interface

`meristax.core` itself re-exports only `update_ema_model` ([`__init__.py`](./__init__.py)). Import everything else from
its submodule.

- `[emamodel.py:update_ema_model]`: `update_ema_model(ema_model, current_params, decay=0.9999)`. `current_params` holds
  the array leaves of the training model, as returned by `eqx.filter(model, eqx.is_array)`. The jitted helper
  `[emamodel.py:_average_params]` does the averaging. It returns a new module whose trainable leaves are
  `decay * ema + (1 - decay) * new`.
- `[tags.py:canonical_tags_for_path]`: `canonical_tags_for_path(path, leaf=None) -> frozenset[str]` infers tags such as
  `norm` and `embedding.position` from a parameter path, `bias` for a last path part named `bias` or ending in `_bias`,
  and `vector` when *leaf* is an array with at most one axis. Children of `attn`, `attention`, `self_attn`,
  `self_attention` and `cross_attn` parents, including entries of a tuple of them, get the `attention` tags.
  `[tags.py:_add_attention_tags]`. `conv` goes to leaves with a path part containing `conv`, `conv.depthwise` to parts
  named `dwconv`, `depthwise_conv` or `depthwise`, and `conv.pointwise` to `pointwise_conv`, `pointwise` or parts
  starting with `pwconv`, all in any case (`Conv_0`, `DWConv`, `PWConv1`) `[tags.py:_add_conv_stage_tags]`.
  `[tags.py:CANONICAL_TAGS]` lists documented tag names (including `embedding.stem`, `mlp.gate`, `mlp.up`, `mlp.down`,
  `block.mlp.{gate,up,down}`, `multimodal.{text,vision,audio,projector}`, `quant.latent`, `quant.frozen`, `quant.scale`,
  `quant.zero_point`, `quant.activation`, and `quant.activation.{input,output,q,k,v,probs}`); `canonical_tags_for_path`
  also emits names outside it, such as `block.N`, `backbone`, `bias`, `weight`, and those from
  `[tags.py:_add_peft_tags]` (`lora`, `adapter`). `[tags.py:_add_mlp_tags]` matches `mlp`, `ffn`, `ffn1`, `ffn2`, and
  `feed_forward` containers and tags `fc1`, `fc2`, `gate`, `up`, and `down` sub-parts (emitting
  `mlp.hidden`/`block.mlp.hidden` on `fc1`, `gate`, and `up`). `[tags.py:Path]` is the `tuple[str | int, ...]` path type
  and `[tags.py:Tagger]` the `(path, leaf) -> Iterable[str]` type. `[tags.py:infer_block_depth]` returns the innermost
  index under `blocks` or `block`, `[tags.py:infer_depth]` returns that index or falls back to the index that follows
  `stages`, `[tags.py:infer_depth_from_tags]` returns the `N` of `block.N` (or `stage.N` with `axis="stage"`) tags and
  raises `ValueError` when they name several indices or `axis` is neither `"block"` nor `"stage"`, and
  `[tags.py:key_path_to_path]` converts a JAX key path to the path form. `[tags.py:resolve_tagger]` returns an explicit
  tagger, else the tree's own `parameter_tags(path, leaf)` method (how a model declares its tagger), else `None`; only
  the object passed is read, not wrappers or containers of models. `meristax.finetune` re-exports
  `canonical_tags_for_path`, `CANONICAL_TAGS`, `infer_depth`, and `infer_depth_from_tags`; `key_path_to_path` is
  available from `meristax.finetune.paths`.
- `[parameters.py:tagged]`: `tagged(*tags, when=None, **field_kwargs)` declares an Equinox field whose leaves carry
  `tags`, optionally only when `when(module)` is true, and raises `ValueError` without tags. `[parameters.py:buffer]` is
  `tagged("buffer", ...)`: an array the module stores but never trains.
- `[parameters.py:module_tags]`, `[parameters.py:buffer_mask]`, `[parameters.py:trainable_mask]`: return the tree with
  each leaf replaced by its module-given tags, by whether it is a buffer, and by whether it is an inexact (floating or
  complex) array outside buffers. `buffer_mask` and `trainable_mask` take an optional `tagger`, else use the one the
  tree declares: a floating leaf it tags `buffer` is a buffer too, for models that cannot declare fields with
  `buffer()`. `trainable_mask` is an Equinox filter specification [parameters.py:\_leaf_tags]
- `[parameters.py:weight_decay_mask]`: `weight_decay_mask(tree, *, no_decay_tags=DEFAULT_NO_DECAY_TAGS, tagger=None)`
  returns whether each leaf decays, with *tagger*, else the tree's declared tagger, else `canonical_tags_for_path`. It
  can be passed directly as an optax `mask`. `[parameters.py:DEFAULT_NO_DECAY_TAGS]` lists biases, norms, layer scales,
  state-space dynamics (`ssm`), arrays with at most one axis (`vector`), position embeddings, learned class, register,
  distillation, and mask tokens, and learned quantization scales/zero-points (`quant.scale`, `quant.zero_point`).
  `module_tags` also tags leaves inside `QArray` and static/anchor `FakeQuantized` quantizer leaves as
  `{"buffer", "quant.frozen"}` (excluded from `trainable_mask` and `weight_decay_mask`), `FakeQuantized.weight` as
  `quant.latent`, and learned `FakeQuantized` quantizer leaves as `quant.scale` / `quant.zero_point` (trainable with
  zero weight decay).
- `[_quantize.py]`: shared lazy `lignax` bridge that checks `"lignax" in sys.modules` before importing `lignax`:
  `REMAT_SAVE_NAME` (the `jax.ad_checkpoint.checkpoint_name` tag preserved across `call_resolved` remat boundaries),
  `QARRAY_CHILD_FIELDS`, `iter_qarray_children`, `is_qarray`, `is_fake_quantized`, `is_quantized_weight`,
  `is_resolution_wrapper`, `is_fixed_code_weight`, `is_peft_wrapper`, `is_act_quant_wrapper`, `is_attention_act_quant`,
  `is_static_quantizer`, `is_learned_quantizer`, `is_dynamic_quantizer`, `is_activation_quantizer`, `is_compute_layer`,
  `is_compute_linear`, `is_linear_module` (`isinstance(node, eqx.nn.Linear) or is_compute_linear(node)`),
  `has_peft_wrappers`, `has_quantized_weights`, `has_quantized_activations`, `has_compute_layers`, `has_quantized_nodes`
  (`has_quantized_weights or has_quantized_activations or has_compute_layers`), `has_unwrapped_quantized_weights`
  (stopping at `is_compute_layer` so compute-owned `QArray`s are self-resolving),
  `require_no_compute_layers(tree, api_name)`, `clear_compute_keys(tree)` (resets ephemeral `quant_key` buffers to
  `None` before serialization or digests), `bind_compute_keys(model, key)` (validates `key is not None`, returns
  pure-float models without importing `lignax`, and otherwise derives live-path
  `stop_gradient(lignax.paths.derive_leaf_key(key, canonical_path, partition_axes=None))` on every compute layer with
  `policy.requires_key == True` and `None` on deterministic ones), `canonical_compute_descriptor(node)` (deterministic
  JSON-encodable dict for `encoder_array_digest` excluding `shard_axes`, `out_feature_axis`, and `quant_key`),
  `strip_act_quant_layer_path` (drops the `"layer"` segments that `ActQuantized` and resolution wrappers add to a path),
  `is_inside_activation_quantizer`, `resolve_unwrapped` (resolves unwrapped quantized weights via `lignax.resolve` while
  stashing both resolution wrappers and compute layers intact and differentiating the scales of fixed-code weights),
  `require_unpacked_qarray`, `logical_weight_shape`, `logical_weight_dtype` (returns `weight.dtype` for plain arrays and
  `ShapeDtypeStruct`, `weight.compute_dtype` for unpacked `QArray`s, `weight.compute_dtype` else `weight.weight.dtype`
  for `FakeQuantized`, and recurses on `weight.base` for fixed-code weights), `logical_owner_slot`, `evaluate_tagger`
  (strips `ActQuantized`'s `"layer"` segment on both float and quantized weights before tagger evaluation, and strips
  `"weight"`, `"bias"`, and projection-slot tags `"attention.*"`, `"block.attention.*"`, `"mlp.*"`, `"block.mlp.*"` on
  leaves inside standalone activation quantizers while preserving block-depth, `"head"`, `"multimodal.*"`, and
  `"quant.*"` tags), `logical_param_count` (counts `ComputeLinear` logical weight/bias sizes while excluding
  `quant_key`, counts trainable standalone `LearnedQuantizer` `raw_scale`/`raw_zero_point`, and counts frozen
  `StaticQuantizer` leaves and `base_scale` as `0`), `materialize_weight_deterministic`, `canonical_quantized_bytes`,
  and `extract_quantization_fingerprint` (fingerprinting weight and activation quantization only, omitting runtime
  compute wrappers; treating standalone activation quantizers as `is_leaf` nodes with structural headers and appending
  child array byte chunks strictly in `canonical_quantized_bytes(..., include_values=True)`).
- `[factory.py:build_model_variant]`:
  `build_model_variant(model_cls, registry, variant, *, pretrained=False, inference_mode=True, key=None, deepcopy_cfg=False, pretrained_identifiers=None, pretrained_label=None, allow_pretrained_overrides=True, dtype=None, device=None, ignore_mismatched_head=False, verify=None, revision=None, limits=None, **overrides)`.
  - It builds `model_cls(**(base_cfg | variant_cfg | overrides), key=key)`, where `registry[variant]` is the pair
    `(base_cfg, variant_cfg)`.
  - When `pretrained=True`, it accepts `variant` only if its identifier (`pretrained_identifiers[variant]`, or `variant`
    itself) is in `meristax._hub.load_manifest()["models"]`, so publishing a checkpoint is all it takes to enable a
    variant. It then traces the model with `eqx.filter_eval_shape` instead of initializing it and calls
    `meristax.serialization._load_built` with that identifier, `inference_mode` and the loading options (`dtype`,
    `device`, `ignore_mismatched_head`, `verify`, `revision`, `limits`); weights resolve only through
    `_hub.pinned_source`, never a local path. `pretrained_label` names the family in the pretrained error messages.
- `[paths.py]`: `path_to_str`/`str_to_path` (the dotted path strings of selectors and bundles),
  `get_at_path(tree, path)`, `is_path_prefix`, `tensor_name` (a checkpoint tensor name from a JAX key path),
  `named_arrays(tree, prefix=())` (every array leaf by tensor name), `state_index_paths(model)`,
  `state_arrays(paths, state)` and `bind_state(paths, state, arrays)` (an `eqx.nn.State` stored as
  `{tensor_name(StateIndex path + subpath): array}` and bound back), `require_state` (the `TypeError` check the others
  share, which `serialization.py` runs before fetching), `is_state_index`, `static_table(method)` (a `property` wrapper
  evaluating a static-config table under `jax.ensure_compile_time_eval()` so compiled and exported graphs hold the table
  as a constant without storing it as a leaf), and `computed_value_settings(model)`, which lists the static fields of
  modules declaring `_has_computed_tables` for identity hashes. `meristax.finetune.paths` re-exports the path helpers.
  `serialization.py`, `finetune/serialization.py`, `finetune/peft/_compat.py` and `vision/_encoder_identity.py` use it.
- `[tags.py:resolve_tagger]`: taggers may receive `leaf=None`, for a module that computes tables, when identity hashes
  ask whether it belongs to the head; they must then decide from the path alone.
- `[intermediates.py:intermediate_indices]`:
  `intermediate_indices(total, *, indices=None, n_last_blocks=None) -> frozenset[int]`. It returns every index by
  default, the last `n_last_blocks` indices, or the given `indices` with negative values wrapped.
  `BlockChunk.intermediate_features` uses it.
- `[_prng.py:split_for_mode]`: `split_for_mode(key, num=2, *, inference)`. It returns `(key,) * num` without splitting
  when `inference is True`, and `jr.split(key, num)` otherwise. This is the key-splitting helper that model forward
  passes use.
- `[_prng.py:split_optional_key]`: `split_optional_key(key, num, *, inference)` returns `(None,) * num` when `key` is
  `None` and `split_for_mode(key, num, inference=inference)` otherwise. Modules whose parts may not all need a key use
  it, so the part that consumes a key reports a missing one.
- `[_prng.py:fold_in_for_mode]`: returns `key` unchanged when `inference is True` or `key is None`, and
  `jr.fold_in(key, data)` otherwise.
- `[_prng.py:default_key_for_mode]`: returns `key` when it is set or when `inference is True`, and `jr.PRNGKey(seed)`
  otherwise.
- `[_prng.py:site_key]`: `site_key(key, site: int | None, *, inference)` returns `key` unchanged when `site is None`
  (avoiding double folding in stacked batched wrappers) and otherwise folds `2**30 + site` into `key` through
  `fold_in_for_mode`. `jr.fold_in(key, i)` equals `jr.split(key, n)[i]` for `i < n`, so the offset keeps a call site's
  key apart from the keys its method already splits from the same `key`; sites are numbered within one method.

Subdirectories:

- [layers/EGM.md](./layers/EGM.md): attention (XLA and opt-in cuDNN), rotary embeddings, FFNs, norms, drop-path, the
  Mamba2 mixer, and generic containers, with string-keyed layer registries and `get_layer`.
- [ops/EGM.md](./ops/EGM.md): state-space scan kernels, softmax/log-softmax/cross-entropy computed in at least float32
  with custom JVPs that stay accurate at high confidence, and a clamped float32 `inverse_sigmoid`.
- [implicit/EGM.md](./implicit/EGM.md): Deep Equilibrium layers (`DEQBlock`, `DEQCell`) solved with `banax`. Their
  injectors, stabilizers and stack strategies are pluggable through registries.

## Invariants

- `[_prng.py:split_for_mode]`: `key=None` is accepted only when `inference is True`. Otherwise it raises `ValueError`.
  `inference=None` counts as stochastic. Forward passes therefore run without a key under static inference. Outside
  inference, the convolution blocks in `meristax.vision.layers` ([../vision/layers/EGM.md](../vision/layers/EGM.md)),
  the tabular MLP helper `[../tabular/layers/mlp.py:_call_mlp]` and PEFT prompt features on Meristax ViTs
  (`[../finetune/peft/prompts.py:_meristax_vit_features]`) additionally fall back to a fixed key through
  `[_prng.py:default_key_for_mode]`.
- `[emamodel.py:update_ema_model]`: it averages only trainable leaves (`trainable_mask`). A model that declares its
  tagger has the buffers it names copied, not averaged; the tagger then runs on traced leaves. Other array leaves, such
  as integer indices and buffers, take the current value, and non-array leaves are kept. `current_params` must have the
  same tree structure as the filtered EMA parameters. It returns a new module and mutates nothing.
- `[parameters.py:weight_decay_mask]`: a leaf decays only when it is trainable and none of its tags (tagger tags plus
  `module_tags`) is in `no_decay_tags`. Buffers, declared or tagged `buffer` by the tagger, never decay, even with
  `no_decay_tags=()`.
- `[parameters.py:module_tags]`: a leaf held directly by a class in `_NORM_REGISTRY` gets `norm` unless its own field
  declares tags, so norms nested in containers such as `eqx.nn.Sequential` are found whatever their field name. A
  `tagged` field gives its tags to every leaf below it.
- `[parameters.py:buffer]`: the marker only affects masks; forward passes must still read buffers through
  `jax.lax.stop_gradient`. Values that follow from static configuration are computed at use instead of being stored.
- `[factory.py:build_model_variant]`: it raises these errors:
  - `KeyError` when `variant` is unknown;
  - `ValueError` before construction when `pretrained=True` and the identifier is not published; the message is
    `_hub.not_published(variant)` followed by the family's (`pretrained_label`) supported variants, or says the family
    has no published weights;
  - `ValueError` (`Loading options (...) need pretrained=True.`) when loading options are given without `pretrained`;
  - `ValueError` when `pretrained=True`, `allow_pretrained_overrides=False` and overrides are given.
- `[factory.py:build_model_variant]`: on configs and keys:
  - Overrides take precedence over `variant_cfg`, which takes precedence over `base_cfg`.
  - The merge builds a new top-level dict but shares nested containers with the registry. `deepcopy_cfg=True` makes a
    deep copy for models that mutate nested config.
  - `key=None` becomes `jax.random.PRNGKey(DEFAULT_SEED)` (42); with `pretrained=True` it only initializes the head
    leaves `ignore_mismatched_head` keeps.
- `[paths.py]`: tensor names follow PyTree paths, never Equinox's `StateIndex.marker`, so a substate (a PMT head's)
  reloads into a standalone module. `named_arrays` names only array leaves (and `eqx.filter_eval_shape` placeholders)
  and raises `ValueError` when two leaves share a name. State binding is one-to-one: `state_index_paths` raises
  `ValueError` for a `StateIndex` reached at two paths, `state_arrays` for a `StateIndex` missing from the state or
  state entries outside the model (pointing to `state.substate(model)`), and `require_state` raises `TypeError` for a
  `state` that is not an `eqx.nn.State`; `bind_state` returns a new state and leaves the template's untouched.
- `[intermediates.py:intermediate_indices]`: it raises `ValueError` in these cases:
  - both `indices` and `n_last_blocks` are given;
  - `total < 0`;
  - `n_last_blocks` is outside `[1, total]`;
  - an index is out of range after negative indices are wrapped.

## Side Effects

- `[factory.py:build_model_variant]`: with `pretrained=True`, it rejects unpublished variants before any I/O. It then
  lazily imports `meristax.serialization._load_built`, which fetches the pinned checkpoint into the Hugging Face cache
  and reads it (network and disk I/O).
- `[factory.py:build_model_variant]`: model constructors can mutate nested config containers that are shared with the
  registry unless `deepcopy_cfg=True`.
- Subpackages fill module-global layer and component registries when imported. See [layers/EGM.md](./layers/EGM.md) and
  [implicit/EGM.md](./implicit/EGM.md).

## Verification

- Run:
  `devenv shell -- uv run pytest tests/core/test_emamodel.py tests/core/test_parameters.py tests/finetune/test_tags.py tests/core/test_factory.py tests/interop/test_prng_free_inference.py tests/vision/test_models.py::test_vit_intermediate_features_last_block_matches_features -q`
- `tests/core/test_emamodel.py` covers `emamodel.py`, `tests/core/test_parameters.py` covers `parameters.py`,
  `tests/core/test_factory.py` covers `factory.py`, `tests/test_serialization.py`,
  `tests/test_stateful_serialization.py` and `tests/test_checkpoint_signature_stability.py` cover `paths.py`, and
  `tests/interop/test_prng_free_inference.py` covers `split_for_mode`, `fold_in_for_mode` and `site_key` in `_prng.py`;
  `split_optional_key` and `default_key_for_mode` have no direct test. `tags.py` is covered through
  `tests/finetune/test_tags.py`, and its `vector` rule through `weight_decay_mask` in `tests/core/test_parameters.py`.
  `intermediates.py` has no direct test: the ViT `intermediate_features(..., n_last_blocks=2)` test exercises it
  indirectly, and its `ValueError` cases are untested.
- The subdirectories each have their own Verification commands.
