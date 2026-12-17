# meristax.onnx

## Overview

Lazy leaf subpackage for offline ONNX deployment profile validation, float and quantized ONNX export with >2 GiB
external-data staging, and dual-pass ONNX Runtime numerical and `Q/DQ` fusion verification. Callers import it directly
as `import meristax.onnx as mxonnx`; neither top-level `meristax`, `meristax.core`, `meristax.quantize`, nor
`meristax.serialization` imports this package.

## Interface

Public exports (lazily resolved via PEP 562 `__getattr__` in [`__init__.py`](./__init__.py)):

- `OnnxProfileName`: `Literal["plain_onnx", "onnx_qdq", "ort_cpu"]` `[_profiles.py:OnnxProfileName]`.
- `OnnxProfileIssue(path, code, message, required_opset=None)` and
  `OnnxProfileReport(ok, profile, opset, required_opset, issues)` with `.raise_for_issues()` (raises `ValueError`)
  `[_profiles.py:OnnxProfileIssue]` `[_profiles.py:OnnxProfileReport]`.
- `validate_onnx_profile(model, profile="onnx_qdq", *, opset=21, allow_unconverted=False) -> OnnxProfileReport`
  `[_profiles.py:validate_onnx_profile]`: validates attention implementation, active low-precision compute layers
  (zero-`lignax`-import `is_compute_layer` check recording `OnnxProfileIssue(code="compute_layer")` directing callers to
  `meristax.quantize.strip_compute(model)`, while scoping the `unmerged_peft` check to
  `has_quantized_weights(model) or has_quantized_activations(model)` so float `LoRA(ComputeLinear)` reports only
  `compute_layer`), `bfloat16` `Conv`/`ConvTranspose` opset floors (`>= 22`), weight and activation encodings via
  `lignax.export_ops.onnx_lowering_params(..., scale_ndim=...)` and `lignax.export_ops.MIN_ONNX_OPSET` (raising
  `float8_e8m0fnu` scales to opset 24; a half-precision compute dtype adds no floor), multi-host addressability, and
  unconverted/packed/PEFT preconditions in one offline pass (`allow_unconverted=True` projects `FakeQuantized` and
  `LearnedQuantizer` to post-`lignax.convert()` encodings for pre-QAT validation).
- `export_onnx(model, fn, *, inputs, output_path=None, profile="auto", opset=21, external_data_threshold=1_932_735_283, input_names=None, output_names=None, model_name=None, **to_onnx_kwargs) -> onnx.ModelProto | Path`
  `[_export.py:export_onnx]`: resolves `"auto"` to `"onnx_qdq"` only when quantized nodes exist, pass `"onnx_qdq"`
  validation, and both `"lignax.dequantize_linear"` and `"lignax.quantize_dequantize_linear"` are registered in
  `jax2onnx.plugins.plugin_system.PLUGIN_REGISTRY` after `import_all_plugins()`, otherwise `"plain_onnx"`. Traces
  `fn(model, *inputs)` via `jax.tree_util.Partial`, lifting deduplicated non-empty `QArray.values` via
  `jax2onnx.StateInput(..., overridable=False)` with `allow_unused_state=True` strictly under `mode="qdq"`, exports
  signed full-range 8-bit `StaticQuantizer` activations as `uint8` on the same grid (zero point + 128) under
  `profile="ort_cpu"` so that ONNX Runtime fuses them whatever reads them, under the same profile exports signed 8-bit
  integer `QArray` weights as `uint8` on the same grid (`_unsigned_weight_codes`: codes and zero point + 128, a shared
  `values` array converted once) because ONNX Runtime saturates `uint8` × `int8` products on x86 CPUs without VNNI and
  multiplies `uint8` × `uint8` exactly, under the same profile replaces an `ActQuantized(eqx.nn.ConvTranspose)` whose
  input, kernel and result are quantized by the equal convolution over the zero-filled input
  (`_integer_transposed_convolutions`: any stride, zero padding only, not `"SAME"`, no cropping padding; quantizing
  after the zeros are inserted is exact because a quantizer maps zero to zero) since ONNX Runtime has no integer
  `ConvTranspose`, stamps canonical `meristax.*` provenance on `ir_model.metadata_props`, recursively sums constant
  tensor bytes across initializers, attributes, subgraphs, and functions, and writes either a single file via
  `meristax._io.atomic_file` or a crash-ordered external-data pair (`<name>.onnx.data` replaced before `<name>.onnx`,
  emitting `meristax.onnx.external_data_file` only when the external payload is non-empty) via `onnx_ir.save`.
- `OutputDiffStats(output_name, max_abs_diff, max_rel_diff, mean_abs_diff, rmse, cosine_similarity)` and
  `OnnxVerificationReport(profile, opset, batches_tested, raw_qdq_ops, fused_quant_ops, float_kernel_ops, remaining_qdq_ops, opt_off_vs_jax, opt_on_vs_opt_off, rounding_margin=0.0, opt_off_vs_jax_rounding_batches=0, opt_on_vs_opt_off_rounding_batches=0)`
  `[_verify.py:OutputDiffStats]` `[_verify.py:OnnxVerificationReport]`.
- `verify_onnx(onnx_model_or_path, model, fn, sample_batches, *, providers=("CPUExecutionProvider",), rtol=None, atol=None, min_cosine_similarity=None, require_qdq_fusion=False, rounding_margin=1e-4) -> OnnxVerificationReport`
  `[_verify.py:verify_onnx]`: rejects active compute layers (`has_compute_layers(model)`) upfront with `ValueError`
  directing callers to `meristax.quantize.strip_compute(model)` before `_import_verify_deps()`, validates structure via
  path-based `onnx.checker.check_model`, warns (`UserWarning`) when fewer than 2 batches are supplied for symbolic batch
  graphs, rejects leaked PRNG/remat/custom-`jax` ops, runs Pass A (`ORT_DISABLE_ALL` vs.
  `eqx.filter_jit(fn)(resolve_unwrapped(model), *batch)`, default `rtol=1e-4, atol=1e-4`) and Pass B (`ORT_ENABLE_ALL`
  pinning `session.qdq_matmulnbits_accuracy_level="0"` vs. Pass A, default `1e-4` float or
  `rtol=1e-2, atol=1e-2, min_cosine_similarity=0.999` quantized), and collects ORT execution-profiler fusion telemetry
  (`fused_quant_ops`, `float_kernel_ops` for the `Conv`/`ConvTranspose`/`MatMul`/`Gemm`/`Einsum` kernels that stayed in
  floating point and their `Fused*` forms, and `remaining_qdq_ops`, bounded to the first `Session/model_run` window and
  counting a node that a `Loop`, `Scan` or `If` body runs several times once (a node is identified with the chain of
  nodes that ran it, since sibling bodies repeat names and indices); all three stay `{}` when the graph has no `Q/DQ`
  node and `require_qdq_fusion=False`, because the profiler does not run) into a temporary JSON file removed in
  `finally`. A batch that fails a pass on a graph with `QuantizeLinear` nodes still passes when every output differs
  from its reference by at most twice the rounding envelope (`_RoundingEnvelope`: the L2 distance the Pass A output
  moves when the unoptimized graph runs with every `QuantizeLinear` boundary shifted by `+rounding_margin` and
  `-rounding_margin` steps); the report counts those batches per pass, and `rounding_margin=0` disables the envelope.
- `shift_rounding_boundaries(model_proto, steps) -> tuple[ModelProto, int]` `[_rounding.py]` (private): copies the model
  and feeds `x + steps * scale` to every `QuantizeLinear` of the main graph, nested subgraphs and function bodies,
  reshaping a scale along an axis to that axis; returns the number of shifted nodes. Nodes whose input and scale types
  are not stated by `value_info`, inputs, outputs, initializers or `Constant` nodes of an enclosing scope, or that use
  `block_size`, keep their boundaries. External tensor data is not loaded: the copy keeps the references.

## Invariants

- **Lazy-import firewalls:** `import meristax.onnx` loads none of `jax2onnx`, `onnx`, `onnx_ir`, `onnxruntime`, or
  `lignax`. Pure-float `validate_onnx_profile`, `export_onnx`, and `verify_onnx` never import `lignax` or
  `meristax.quantize`. Missing export dependencies raise `ImportError` naming `meristax[onnx]`; missing `onnxruntime`
  raises `ImportError` naming `onnxruntime` or `onnxruntime-gpu` (`meristax[onnx]` intentionally omits CPU `onnxruntime`
  to avoid package conflicts with `onnxruntime-gpu`).
- **Fail-closed profile and tracing checks:** Explicit `profile="onnx_qdq"` / `"ort_cpu"` raises `ValueError` on any
  profile violation and `RuntimeError` when `PLUGIN_REGISTRY` lacks the `lignax.*` `Q/DQ` plugins. Passing `return_mode`
  in `to_onnx_kwargs`, passing `output_path=None` when constant bytes reach `external_data_threshold`, leaked PRNG/remat
  ops, tolerance violations, or `require_qdq_fusion=True` with zero fused operators raise `ValueError`. Missing-PRNG-key
  errors during tracing append an `inference=True` hint.
- **No >2 GiB in-memory `ModelProto`:** External-data exports stay in `onnx_ir` and write directly to disk;
  `verify_onnx` inspects file paths via `onnx.checker.check_model(str(path))` and
  `onnx.load(..., load_external_data=False)` and reads only kilobyte-scale ORT Chrome-trace profiler JSON.

## Side Effects

- `export_onnx` creates parent directories and writes `<output_path>` (and `<output_path>.data` when spilling external
  data, or unlinks stale `<output_path>.data` on single-file writes) through same-directory staging directories or
  `meristax._io.atomic_file`.
- `verify_onnx` writes an ONNX Runtime profiler JSON file inside a temporary directory when `Q/DQ` ops are present or
  `require_qdq_fusion=True`, removing it in `finally`.

## Verification

```bash
devenv shell -- uv run pytest tests/interop/test_onnx_quantized.py tests/interop/test_onnx_export.py tests/conversion/test_cli.py -q
```
