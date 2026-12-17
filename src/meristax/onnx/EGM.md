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
  `lignax.export_ops.onnx_lowering_params(..., scale_ndim=...)` and `lignax.export_ops.MIN_ONNX_OPSET` (including opset
  24 for `float8_e8m0fnu` scales), multi-host addressability, and unconverted/packed/PEFT preconditions in one offline
  pass (`allow_unconverted=True` projects `FakeQuantized` and `LearnedQuantizer` to post-`lignax.convert()` encodings
  for pre-QAT validation). Dynamic activations require `plain_onnx`. Q/DQ requires nearest rounding, one FP32 or E8M0
  scale level, and per-tensor or per-channel scales with one retained axis. Weights can also use narrow signed codes and
  blocked grids without further reductions. `ort_cpu` narrows this to FP32-scaled 8-bit tensor/channel weights, 4-bit
  `eqx.nn.Linear` weights (also blocked), FP32 compute for quantized weights and static full-range 8-bit activations
  with one FP32 scale. The offline result covers encodings and opsets. It cannot certify converter IR or provider
  support.
- `export_onnx(model, fn, *, inputs, output_path=None, profile="auto", opset=21, external_data_threshold=1_932_735_283, input_names=None, output_names=None, model_name=None, optimize_w4=False, **to_onnx_kwargs) -> onnx.ModelProto | Path`
  `[_export.py:export_onnx]`: resolves `"auto"` to `"onnx_qdq"` only when quantized nodes exist, pass `"onnx_qdq"`
  validation, and both `"lignax.dequantize_linear"` and `"lignax.quantize_dequantize_linear"` are registered in
  `jax2onnx.plugins.plugin_system.PLUGIN_REGISTRY` after `import_all_plugins()`, otherwise `"plain_onnx"`. Traces
  `fn(model, *inputs)` via `jax.tree_util.Partial`, lifting deduplicated non-empty `QArray.values` via
  `jax2onnx.StateInput(..., overridable=False)` with `allow_unused_state=True` strictly under `mode="qdq"`.
  `_prepare_codes` converts shared integer codes once and keeps each use's scales and zero points. `plain_onnx` widens
  FP32-scaled sub-byte integer weights to 8 bits on the same grid, keeps wider FP32-scaled integers and materializes
  other weights once per `QArray` at compute precision before tracing. Budget for those larger constants. Lignax traces
  dynamic and static activation arithmetic. For FP8 with ordinary scales, plain export uses the forward pass's rounded
  reciprocal while ONNX `QuantizeLinear` divides by the true scale. Check midpoints separately. `ort_cpu` shifts signed
  8-bit weights and full-range signed 8-bit static activations to unsigned codes and zero points (+128) for broader
  fusion and to avoid saturated pair sums on x86 without VNNI. Preserve the calibrated activation scale and use
  `range=fixed` on the shifted copy. `_integer_transposed_convolutions` rewrites eligible
  `ActQuantized(eqx.nn.ConvTranspose)` layers with quantized input, kernel and result to a convolution over a
  zero-filled input at any stride. Only built-in Equinox classes with `"VALID"` or explicit zero padding qualify. Skip
  `"SAME"`, `"SAME_LOWER"`, circular padding and any padding that would crop the expanded input. Custom subclasses
  retain their calls and padding rules. Quantizing after insertion is exact because the quantizer maps zero to zero. The
  exporter stamps `meristax.*` provenance and counts each serialized occurrence of tensor data across initializers,
  attributes, subgraphs and functions. It writes one file via `meristax._io.atomic_file` or stages an external-data pair
  via `onnx_ir.save`. The latter replaces `<name>.onnx.data` before `<name>.onnx` and emits
  `meristax.onnx.external_data_file` only for non-empty payloads. The pair is not atomic. `optimize_w4=True` requires
  explicit `profile="ort_cpu"` and a compatible `StateInput` signature. Only fixed, two-dimensional INT4/UINT4 codes get
  `allow_layout_change=True`. The exporter proves single use and may move the unique initializer into a loop body. The
  metadata flag `meristax.onnx.optimize_w4="true"` records permission. Verify actual dispatch separately.
- `OutputDiffStats(output_name, max_abs_diff, max_rel_diff, mean_abs_diff, rmse, cosine_similarity)` and
  `OnnxVerificationReport(profile, opset, batches_tested, raw_qdq_ops, fused_quant_ops, float_kernel_ops, remaining_qdq_ops, opt_off_vs_jax, opt_on_vs_opt_off, rounding_margin=0.0, opt_off_vs_jax_rounding_batches=0, opt_on_vs_opt_off_rounding_batches=0, matmulnbits_accuracy_level="0", intra_op_num_threads=0, session_providers=(), provider_ops={})`
  `[_verify.py:OutputDiffStats]` `[_verify.py:OnnxVerificationReport]`.
- `verify_onnx(onnx_model_or_path, model, fn, sample_batches, *, providers=("CPUExecutionProvider",), rtol=None, atol=None, min_cosine_similarity=None, require_qdq_fusion=False, rounding_margin=1e-4, matmulnbits_accuracy_level="0", intra_op_num_threads=0) -> OnnxVerificationReport`
  `[_verify.py:verify_onnx]`: rejects active compute layers (`has_compute_layers(model)`) upfront with `ValueError`
  directing callers to `meristax.quantize.strip_compute(model)` before `_import_verify_deps()`, validates structure via
  path-based `onnx.checker.check_model`, warns (`UserWarning`) when fewer than 2 batches are supplied for symbolic batch
  graphs, rejects leaked PRNG/remat/custom-`jax` ops, runs Pass A (`ORT_DISABLE_ALL` vs.
  `eqx.filter_jit(fn)(resolve_unwrapped(model), *batch)`, default `rtol=1e-4, atol=1e-4`) and Pass B (`ORT_ENABLE_ALL`
  setting `session.qdq_matmulnbits_accuracy_level` to `"0"` by default, `"1"` for FP32, `"4"` to permit INT8 or leaving
  it unset with `None` vs. Pass A, default `1e-4` float or `rtol=1e-2, atol=1e-2, min_cosine_similarity=0.999`
  quantized). All verifier sessions share the requested nonnegative integer thread count (0 for ORT's choice) and
  disable idle spinning and runtime retry on another provider. Accept an ordered nonempty sequence of distinct provider
  names or `(name, options_dict)` entries. Require registration in every session and record the optimized session's
  `session_providers`. ORT can still partition nodes onto CPU. Both primary sessions stay resident. Require at least one
  output element across batches. Comparisons consume one batch at a time, require finite floating outputs and exact
  integer and boolean outputs, accumulate errors per element in bounded FP64 chunks and take the lowest per-batch
  cosine. Both tolerances must be finite and nonnegative. Minimum cosine must lie in `[-1, 1]`. CPU-only verification of
  `ort_cpu` exports with `optimize_w4=True` rejects power-of-two K blocks larger than 256 on ORT before 1.32. The check
  matches the untransposed right operand of a product within each graph body. Offline profile validation and export
  remain independent of installed ORT versions. ORT profiling stops after the first optimized run. It counts
  `fused_quant_ops`, `float_kernel_ops` for the `Conv`/`ConvTranspose`/`MatMul`/`Gemm`/`Einsum` kernels that stayed in
  floating point and their `Fused*` forms, and `remaining_qdq_ops`. Identity includes the parent chain, operation, name,
  index and provider. `provider_ops` gives counts by execution provider. Required fusion must occur on an explicitly
  requested provider. Repeated `Loop`, `Scan` and `If` events contribute each distinct executed identity once. Revisit
  children after a branch change. Identical event identities cannot distinguish two nodes in sibling branches. Without
  Q/DQ and with `require_qdq_fusion=False` profiling is off and all three counts stay `{}`. A batch whose floating
  outputs miss tolerance on a graph with `QuantizeLinear` nodes can pass if each failing output's L2 distance stays
  within twice the rounding envelope. `_RoundingEnvelope` combines the squared Pass A output changes under
  `+rounding_margin` and `-rounding_margin` shifts and takes the square root. A changed output shape or nonfinite
  envelope raises. Discrete outputs cannot use this allowance. The report counts those batches per pass, and
  `rounding_margin=0` disables the envelope. The report records the requested session setting. Only
  `benchmarks/onnx_quantized.py` serializes the small optimized graphs to inspect resulting attributes. The verifier
  keeps the external-data path bounded.
- `shift_rounding_boundaries(model_proto, steps) -> tuple[ModelProto, int]` `[_rounding.py]` (private): copies the model
  and feeds `x + steps * scale` to eligible `QuantizeLinear` nodes of the main graph, nested subgraphs and function
  bodies. Return the number of shifted nodes. Reshape channel scales along their axis. Shift only when input and scale
  have the same known FP16, FP32 or FP64 dtype and the required ranks are known. Skip blocked quantization. A copy with
  external data retains references to the original files.

## Invariants

- **Lazy-import firewalls:** `import meristax.onnx` loads none of `jax2onnx`, `onnx`, `onnx_ir`, `onnxruntime`, or
  `lignax`. Pure-float `validate_onnx_profile`, `export_onnx`, and `verify_onnx` never import `lignax` or
  `meristax.quantize`. Missing export dependencies raise `ImportError` naming `meristax[onnx]`; missing `onnxruntime`
  raises `ImportError` naming both runtime packages. jax2onnx 0.19.0, 0.19.1 and 0.20.0 pull in CPU `onnxruntime`. Use a
  separate environment for `onnxruntime-gpu` because both wheels install the same module.
- **Fail-closed profile and tracing checks:** Explicit `profile="onnx_qdq"` / `"ort_cpu"` raises `ValueError` on any
  profile violation and `RuntimeError` when a quantized model needs missing `lignax.*` `Q/DQ` plugins. Passing
  `return_mode` in `to_onnx_kwargs`, passing `output_path=None` when constant bytes reach `external_data_threshold`,
  leaked PRNG/remat ops, tolerance violations, or `require_qdq_fusion=True` with zero fused operators raise
  `ValueError`. Missing-PRNG-key errors during tracing append an `inference=True` hint.
- **External data:** Keep large weights in initializers. The external writer moves graph and subgraph initializers
  larger than 1 KiB to disk. Tensor attributes stay inline. `verify_onnx` uses `onnx.checker.check_model(str(path))` and
  `onnx.load(..., load_external_data=False)`. The temporary JSON profile scales with first-run events.

## Side Effects

- `export_onnx` creates parent directories and writes `<output_path>` (and `<output_path>.data` when spilling external
  data, or unlinks stale `<output_path>.data` on single-file writes) through same-directory staging directories or
  `meristax._io.atomic_file`.
- `verify_onnx` writes an ONNX Runtime profiler JSON file inside a temporary directory when `Q/DQ` ops are present or
  `require_qdq_fusion=True`. The temporary directory is removed on exit.

## Verification

```bash
devenv shell -- uv run pytest tests/interop/test_onnx_quantized.py tests/interop/test_onnx_export.py tests/conversion/test_cli.py -q
```

In an environment with the fixed-weight exporter, `onnx-ir>=1.2.0` and ONNX Runtime CPU 1.28 or 1.32, run
`JAX_PLATFORMS=cpu python benchmarks/onnx_quantized.py` to check layout, session settings and loop dispatch.
