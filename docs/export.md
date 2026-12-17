# Exporting to ONNX

Meristax models are pure JAX functions of their inputs, and the lazy `meristax.onnx` (`mxonnx`) subpackage wraps
[jax2onnx](https://github.com/enpasos/jax2onnx), `onnx`, and `onnx-ir` to validate deployment profiles, export float and
quantized models (including >2 GiB external-data graphs), and verify outputs and `Q/DQ` fusion in
[ONNX Runtime](https://onnxruntime.ai/). Use it when deploying a Meristax backbone outside JAX.

For export and CPU verification, use a fresh environment. The `onnx` extra installs jax2onnx, which depends on the CPU
`onnxruntime` package. Request the tested runtime range explicitly. From a [local checkout](getting-started.md#install)
with the sibling Lignax source, use
`uv pip install --python .venv/bin/python -e ../lignax -e ".[onnx]" "onnxruntime>=1.28"`. After publication, install the
matching major release.

```bash
pip install "meristax[onnx]>=3,<4" "onnxruntime>=1.28"
```

For GPU inference, move the exported graph and any external data to a separate environment with
[`onnxruntime-gpu`](https://onnxruntime.ai/docs/install/). Both distributions supply the same Python module.
[Install only one per environment](https://onnxruntime.ai/docs/get-started/with-python.html).

Importing `meristax.onnx` leaves `jax2onnx`, `onnx`, `onnx_ir`, `onnxruntime`, and `lignax` unloaded until you call
`validate_onnx_profile`, `export_onnx`, or `verify_onnx`; pure-float exports never import `lignax`.

## Export and verify a feature extractor

Export a function `fn(model, *inputs)` of arrays only: call one endpoint with the Python value `inference=True` and
batch with `jax.vmap`. A static `inference=True` keeps the graph free of PRNG operations, which ONNX cannot express, so
the call needs no key. A string in an input shape, such as `"B"`, makes that dimension dynamic in the ONNX graph.

```python docs-test:requires=jax2onnx,onnx,onnx_ir,onnxruntime
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

import meristax.finetune as mxft
import meristax.onnx as mxonnx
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


def extract(m, images):  # (B, 3, 32, 32) -> (B, tokens, dim)
    return jax.vmap(lambda image: m.features(image, inference=True))(images)


out_path = mxonnx.export_onnx(
    model,
    extract,
    inputs=[("B", 3, 32, 32)],
    output_path=Path("vit_features.onnx"),
    opset=18,
    input_names=["images"],
    output_names=["features"],
)
```

Pass `output_path=None` (the default) for an in-memory `onnx.ModelProto` or `output_path=Path(...)` for a file. At
`external_data_threshold` (about 1.8 GiB by default), a path is required. The estimate counts serialized tensor
occurrences, including attributes and function bodies. The writer moves graph and subgraph initializers larger than 1
KiB into [external data](https://onnx.ai/onnx/repo-docs/ExternalData.html) at `<name>.onnx.data` when present. Tensor
attributes stay inline, so keep very large constants in initializers. The payload and graph are replaced separately, in
that order. Write to a fresh directory before switching live readers to the new pair.

`mxonnx.verify_onnx` checks ONNX graph structure, asserts zero leaked PRNG/remat ops, and runs a dual-pass ONNX Runtime
comparison—Pass A (`ORT_DISABLE_ALL` vs. JAX) and Pass B (`ORT_ENABLE_ALL` vs. Pass A). Supply at least two distinct
batch sizes when exporting a symbolic `"B"` dimension:

```python docs-test:requires=jax2onnx,onnx,onnx_ir,onnxruntime
sample_batches = [
    (np.asarray(jr.normal(jr.PRNGKey(1), (1, 3, 32, 32))),),
    (np.asarray(jr.normal(jr.PRNGKey(4), (4, 3, 32, 32))),),
]
report = mxonnx.verify_onnx(out_path, model, extract, sample_batches)
assert report.batches_tested == 2
assert report.opt_off_vs_jax[0].max_abs_diff < 1e-4
assert report.opt_on_vs_opt_off[0].max_abs_diff < 1e-4
```

## Export an embedding with a feature specification

To export a pooled embedding rather than raw tokens, wrap `mxft.extract_features` with a `FeatureSpec`. The spec fixes
the endpoint, token selection and pooling, so the exported graph matches what your training code extracted (see
[Feature specifications](finetuning/feature_specs.md)):

```python docs-test:requires=jax2onnx,onnx,onnx_ir,onnxruntime
spec = mxft.FeatureSpec(
    endpoint="forward_features",
    output_layout="BNC",
    token_selection="cls",
    pooling=None,
)


def embed(m, images):  # (B, 3, 32, 32) -> (B, dim)
    return jax.vmap(lambda image: mxft.extract_features(m, image, feature_spec=spec, inference=True))(images)


embed_proto = mxonnx.export_onnx(
    model,
    embed,
    inputs=[("B", 3, 32, 32)],
    opset=18,
    input_names=["images"],
    output_names=["embedding"],
)
embed_report = mxonnx.verify_onnx(embed_proto, model, embed, sample_batches)
assert embed_report.opt_off_vs_jax[0].max_abs_diff < 1e-4
```

## Export and verify quantized models

`meristax.onnx` supports three deployment profiles (plus `profile="auto"`):

| Profile        | Lowering mode | Purpose                                                                                                                               |
| -------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `"plain_onnx"` | `plain_onnx`  | Float inference and arithmetic fake quantization. Use for dynamic activations, NF4 and NVFP4.                                         |
| `"onnx_qdq"`   | `qdq`         | Official ONNX `QuantizeLinear` / `DequantizeLinear` lowering (`opset >= 18`, up to opset 25; requires `jax2onnx` `lignax.*` plugins). |
| `"ort_cpu"`    | `qdq`         | ONNX Runtime CPU fusable subset (`int8`/`uint8`/`int8_narrow` weights, `int4`/`uint4` `Linear` weights at opset 21+, per-tensor A8).  |

Use `mxonnx.validate_onnx_profile(..., allow_unconverted=True)` before QAT to check a proposed encoding and opset. For
export, convert QAT weights and learned ranges with `lignax.convert`. After fixed-code tuning use
`mxq.freeze_codes(model)`. For resident packed tables, use `lignax.unpack_tree(model)` on an export copy. Every profile,
including `"auto"`, requires unpacked, converted weights.

`profile="auto"` selects `"onnx_qdq"` when the quantized model passes validation and `jax2onnx` registers both Lignax
plugins. Otherwise it selects `"plain_onnx"`. Explicit profiles enforce their requirements. Conversion or runtime errors
propagate in every mode. Verify the graph on your target provider. For instance, ONNX Runtime CPU 1.28 and 1.32 lack
kernels for several valid FP4 and E8M0 Q/DQ graphs. Use plain export for those cases.

The PyPI wheels for `jax2onnx` 0.19.0 and [0.20.0](https://pypi.org/project/jax2onnx/0.20.0/) lack both Lignax plugins.
With those wheels, `auto` uses arithmetic export. For Q/DQ, install a build with the plugins and its dependencies in a
clean environment. Check the
[tested builds and capabilities](designs/04-activation-quantization-and-onnx.md#65-cpu-qualification) before relying on
integer kernels.

**Plain export** keeps FP32-scaled integer weights on their original grid. It widens 2-, 3- and 4-bit values and zero
points to 8 bits for runtime compatibility. Codebooks, floating formats and weights with other scale dtypes are
dequantized once to their compute dtype before tracing. Budget for those larger weights. Static and dynamic activations
can still round at inference, including nearest-rounded affine integers, MXFP4, MXFP8 and NVFP4. Custom quantizers need
a traceable inference path.

For static FP8 activations with FP32 scales, plain export follows Lignax and multiplies by a rounded FP32 reciprocal.
ONNX [QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) divides by the scale. Near a rounding
boundary these can select adjacent codes. Use `profile="plain_onnx"` to preserve the JAX scaling rule. If you need Q/DQ,
verify representative batches and compare task quality. A fixed `rounding_margin` can miss high-magnitude FP8 ties.

**CPU export** shifts signed 8-bit codes and zero points by 128, preserving the grid. Unsigned activations allow more
fusions. Unsigned weights avoid
[saturated pair sums on some x86 CPUs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

On Q/DQ graphs, inspect all three counts in the verification report. `fused_quant_ops` lists executed quantized kernels
such as `QLinearConv`, `QGemm` and `MatMulNBits`. `float_kernel_ops` counts the `Conv`, `ConvTranspose`, `MatMul`,
`Gemm` and `Einsum` kernels (including fused variants) that still ran in floating point. `remaining_qdq_ops` counts
executed quantizers and dequantizers. The verifier profiles only the first optimized run and counts a loop body node
once across iterations. Include at least one nonempty output across your sample batches.

For an FP32 check against a CPU JAX reference, pass
`providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0})]`. The CUDA provider can otherwise use
[TF32](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#use_tf32) even with graph
optimizations disabled. Check again with the actual serving settings. The
[RTX 4080 comparison](designs/04-activation-quantization-and-onnx.md#67-cuda-projection-checks) shows why the arithmetic
and dispatch checks are separate.

Each requested provider must be available. ONNX Runtime can still place individual nodes on CPU. Check
`session_providers` for registered providers and `provider_ops` for the operators each executed on the profiled batch.
With `require_qdq_fusion=True`, at least one quantized kernel must run on a requested provider. Leave CPU out of the
list when testing whether CUDA itself runs one. Measure latency and task quality separately.

```python docs-test:requires=jax2onnx,onnx,onnx_ir,onnxruntime
import lignax

import meristax.quantize as mxq

# 1. Pre-QAT offline profile validation (allow_unconverted=True projects FakeQuantized + LearnedQuantizer):
w_plan = mxq.weight_plan(model, lignax.presets.w8_per_channel, min_in_features=16)
qat_w = lignax.prepare(model, w_plan)
a_plan = mxq.activation_plan(qat_w, lignax.presets.a8_learned_per_tensor, asymmetry="auto")
qat_wa, _ = mxq.calibrate_activations(
    qat_w,
    a_plan,
    lambda m, imgs: jax.vmap(lambda x: m.features(x, inference=True))(imgs),
    [(jnp.asarray(sample_batches[0][0]),)],
    mode="learned",
)
pre_qat_report = mxonnx.validate_onnx_profile(
    qat_wa, profile="ort_cpu", opset=21, allow_unconverted=True
)
assert pre_qat_report.ok

# 2. Convert QAT weights & activations, export with profile="auto", and verify in ORT:
converted_wa = lignax.convert(qat_wa)
wa_onnx_path = mxonnx.export_onnx(
    converted_wa,
    extract,
    inputs=[("B", 3, 32, 32)],
    output_path=Path("vit_w8a8.onnx"),
    profile="auto",
    opset=21,
    input_names=["images"],
    output_names=["features"],
)
wa_report = mxonnx.verify_onnx(wa_onnx_path, converted_wa, extract, sample_batches)
assert wa_report.opt_off_vs_jax[0].max_abs_diff < 1e-4
```

### Verify a four-bit linear layer on CPU

For a fixed INT4 or UINT4 linear layer, `profile="ort_cpu", optimize_w4=True` allows the exporter to store weights in
input-by-output order. This can let ONNX Runtime use `MatMulNBits` for both batched and sequence inputs. The default
`False` preserves the stored layout. Neither option modifies your model or checkpoint. For CPU verification use ONNX
Runtime 1.28 or newer. The extra alone permits older versions. A file can load and match JAX on an older runtime while
the per-output W4 projection still runs in floating point. Set `require_qdq_fusion=True` and inspect the operator
counts.

For grouped weights, choose K blocks of 16, 32, 64, 128 or 256 for compatibility across the tested CPU versions. An
offline profile check cannot establish kernel support. Verify the exported file with the runtime you will deploy. With
layout optimization enabled, CPU verification rejects power-of-two K blocks larger than 256 on ORT before 1.32. For
larger blocks keep `optimize_w4=False` or qualify a newer CPU runtime. The
[runtime checks](designs/04-activation-quantization-and-onnx.md#65-cpu-qualification) include 512 and 1024.

This example needs a jax2onnx build with both Lignax Q/DQ plugins and `StateInput(allow_layout_change=...)`. The tested
local 0.20.0 candidate requires `onnx-ir>=1.2.0` to preserve metadata in loop bodies. Check capabilities when switching
builds. An explicit unsupported request raises an error. For an arithmetic export use `profile="plain_onnx"` and leave
`optimize_w4` off.

```python docs-test:requires=jax2onnx.converter.four_bit_weights,onnx,onnx_ir,onnxruntime
import equinox as eqx

linear = eqx.nn.Linear(128, 32, key=jr.key(1), dtype=jnp.float32)
w4, _ = mxq.quantize_ptq(linear, weights=mxq.WeightPTQConfig(lignax.presets.w4_per_channel, method="rtn"))
samples = np.random.default_rng(42).standard_normal((16, 128), dtype=np.float32)


def project(layer, rows):
    return jax.vmap(layer)(rows)


path = mxonnx.export_onnx(
    w4,
    project,
    inputs=[jax.ShapeDtypeStruct(samples.shape, jnp.float32)],
    output_path=Path("projection.onnx"),
    profile="ort_cpu",
    optimize_w4=True,
)
reference = mxonnx.verify_onnx(
    path, w4, project, [(samples,)], matmulnbits_accuracy_level="1", require_qdq_fusion=True
)
assert reference.fused_quant_ops == {"MatMulNBits": 1}
assert not reference.float_kernel_ops
```

Verify the saved graph again with the settings of your serving session. The verifier applies
`matmulnbits_accuracy_level` to the optimized session only and records the request in its report.

| Argument        | Meaning                                                                                                    |
| --------------- | ---------------------------------------------------------------------------------------------------------- |
| `"0"` (default) | Explicit zero, retained for comparisons with earlier verification runs.                                    |
| `"1"`           | Request FP32 inputs to the fused product.                                                                  |
| `"4"`           | Permit INT8 input quantization. Measure the effect on task accuracy.                                       |
| `None`          | Leave the session option unset. ONNX Runtime CPU 1.28 and 1.32 selected level 4 on the tested projections. |

Use the same value for `session.qdq_matmulnbits_accuracy_level` in your ORT session, omitting it for `None`. A
successful FP32 check can coexist with a failing deployment check. Keep the two results separate. Compare held-out
predictions with the float and JAX baselines before enabling a serving configuration. The
[runtime measurements](designs/04-activation-quantization-and-onnx.md#65-cpu-qualification) include a reproducible
command and a pretrained encoder example.

Match `verify_onnx(..., intra_op_num_threads=1)` to a single-threaded CPU deployment. The default `0` lets ONNX Runtime
choose. Thread count can change reductions enough to cross a quantization boundary. The report records the requested
count. Measure latency separately in the serving session.

### How `verify_onnx` treats rounding boundaries

The verifier compares one batch at a time with both ORT sessions resident. Integer and boolean outputs must match
exactly and floating outputs must be finite. For each output the report takes the maximum absolute and relative errors
(relative denominator `max(abs(reference), 1e-12)`), mean absolute and root mean square errors across all elements, and
lowest per-batch cosine similarity. Supply finite nonnegative `rtol` and `atol` and a minimum cosine in `[-1, 1]` to
override the defaults.

Pass A and the floating-point version of Pass B default to `rtol=1e-4, atol=1e-4`. For quantized models Pass B uses
`rtol=1e-2, atol=1e-2, min_cosine_similarity=0.999`. Even a tiny change in floating-point operation order can move a
value across a rounding boundary. Later layers can amplify a one-code difference.

If a batch exceeds tolerance, two extra unoptimized sessions can measure this sensitivity. They shift eligible
`QuantizeLinear` inputs by `±rounding_margin * scale` (default margin `1e-4`). This needs matching floating input and
scale types and excludes blocked quantizers. For each failing output the verifier compares the L2 error with twice the
combined L2 displacement from the two runs. A pass within this bound can still hide a defect of comparable size.

- `opt_off_vs_jax_rounding_batches` and `opt_on_vs_opt_off_rounding_batches` count the batches of each pass that passed
  only within the margin. On a small model few inputs reach a rounding boundary, so most batches should pass without it,
  and a pass in which every batch needs the margin points at a systematic difference.
- `rounding_margin=0` turns the margin off and leaves only the tolerances.

The pretrained TIPS ViT-B/14 needed the margin on every tested batch. One 448 px image sends 2.5e8 values through the
quantizers of a W8A8 ViT-B/14 with 1026 tokens, and about 240 of them lie within `1e-6` steps of a boundary. Twelve
blocks spread those steps over the whole output. With static min-max activations, the integer ONNX model and the JAX
model agree to a cosine similarity of 0.96 to 0.97, and each has the same similarity to the floating-point model (0.871
and 0.870 on average over six batches, within 0.01 of each other on every batch). The JAX model alone shows the same
sensitivity: the same images evaluated one at a time and in a batch of four agree to 0.983, where the floating-point
model returns identical features. Comparing outputs cannot tell more than that. Before deploying such a model, compare
the task metric of the exported model with that of the JAX model on held-out data.

One systematic difference has a fix: `QLinearConv` and `QGemm` round the bias to a multiple of
`input scale * weight scale`, while float kernels add it as it is. `mxq.calibrate_activations(mode="static")` rounds the
biases to that grid, and so does `mxq.quantize_ptq` with static ranges (see
[Static and learned calibration](quantization.md#static-and-learned-calibration)); after QAT, or when the weights are
converted after the activations are calibrated, call `mxq.align_biases(model)` on the converted model before exporting
it.

### Run on ONNX Runtime integer kernels

For the W8A8 kernels below, a product needs both operands quantized and a convolution also needs its result quantized.
Weight-only projections have a separate path through `MatMulNBits`. Part of a default W8A8 export stays in floating
point. With `profile="ort_cpu"`, these switches extend coverage:

| Switch                                            | What it moves to an integer kernel                                                                         |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `weight_plan(..., allow_conv=True)`               | Convolution kernels, grouped and depthwise ones included (`activation_plan` selects their inputs already). |
| `activation_plan(..., include_conv_outputs=True)` | Convolutions (`QLinearConv`), which need a quantized result.                                               |
| `activation_plan(..., include_qkv_inputs=True)`   | The query-key and probability-value products of attention (`MatMulIntegerToFloat`).                        |
| `include_head=True` on both plans                 | The classification head.                                                                                   |
| `include_embeddings=True` on both plans           | Patch and token embedding projections.                                                                     |
| `weight_plan(..., min_in_features=1)`             | Projections narrower than the default of 64 input features.                                                |

Quantize the kernel of every convolution whose input and result are quantized, with `allow_conv=True` (and
`include_embeddings=True` for patch embeddings). ONNX Runtime converts a kernel left in floating point to `int8` itself,
which changes the results, and `verify_onnx` then reports that the optimized session differs.

The [trained MobileNetV3 control](designs/04-activation-quantization-and-onnx.md#66-mobile-convolution-coverage)
compares a mixed W4/W8 storage alternative and a deployable W8A8 model on CIFAR-10. It checks every batch, reports
rejected convolution paths and counts fused products.

Every switch adds quantizers, so measure accuracy again after turning one on. `float_kernel_ops` then tells what is
left:

```python docs-test:requires=jax2onnx.plugins.lignax,onnx,onnx_ir,onnxruntime
full_w = lignax.convert(
    lignax.prepare(
        model,
        mxq.weight_plan(
            model,
            lignax.presets.w8_per_channel,
            min_in_features=1,
            allow_conv=True,
            include_head=True,
            include_embeddings=True,
        ),
    )
)
full_plan = mxq.activation_plan(
    full_w,
    lignax.presets.a8_static_per_tensor,
    include_head=True,
    include_embeddings=True,
    include_qkv_inputs=True,
    include_conv_outputs=True,
)
full_wa, _ = mxq.calibrate_activations(
    full_w,
    full_plan,
    extract,
    [(jnp.asarray(batch),) for (batch,) in sample_batches],
    mode="static",
)
full_path = mxonnx.export_onnx(
    full_wa,
    extract,
    inputs=[("B", 3, 32, 32)],
    output_path=Path("vit_integer.onnx"),
    profile="ort_cpu",
    opset=21,
)
full_report = mxonnx.verify_onnx(full_path, full_wa, extract, sample_batches)
assert full_report.float_kernel_ops == {}
assert set(full_report.fused_quant_ops) == {"MatMulIntegerToFloat", "QLinearConv"}
```

Some operators stay in floating point whatever the plan:

- the activation products of attention layers without quantizer slots, which `explain_activations` lists as
  `unsupported_attention`: only softmax attention has slots, so `LinearAttention` (`Mlla`), `RFAttention`
  (`ReduceFormer`), `LinearAngularAttention`, `AttentionPool` and `AttentionPoolingClassifierHead` keep float products
  while their projections run on integer kernels (see
  [Limitation: only softmax attention has attention sites](quantization.md#limitation-only-softmax-attention-has-attention-sites));
- the two products of the `VSSD` state-space mixer, which has no quantizer slots either;
- `WeightNormLinear` layers, which it lists as `unsupported_module`;
- transposed convolutions outside `profile="ort_cpu"`. ONNX Runtime has no integer `ConvTranspose`. For built-in Equinox
  transposed convolutions, `ort_cpu` can insert zeros between neighbours and run `QLinearConv`. This requires quantized
  inputs, kernels and outputs. Use `"VALID"` or explicit zero padding that leaves the expanded input intact. The rewrite
  skips custom subclasses, `"SAME"`, `"SAME_LOWER"`, circular padding and cropping.
- the convolution of `ATConv` (`AttNet`) whose kernel is computed from its input: a generated kernel is an activation,
  not a weight, so no plan converts it. With a static batch it is one floating-point `Conv`; with a symbolic batch it
  exports as multiplications and sums, which `float_kernel_ops` does not count;
- products that export as `Einsum`;
- a product whose result goes through `jnp.clip` or `jax.nn.relu` and then another floating-point operator: ONNX Runtime
  1.28 keeps that `MatMul` in floating point, and runs it on integers when `jnp.maximum` clamps the result instead;
- quantized layers that a solver loop evaluates, as in `DEQ`: their kernels and biases reach the loop body as loop
  inputs, and ONNX Runtime does not fuse such a convolution.

`profile="onnx_qdq"` keeps signed activation and weight codes, the form TensorRT expects. A default ONNX Runtime session
then fuses an activation only while a single operator reads it. The session option `session.qdqisint8allowed` recovers
part of those kernels, fewer than the unsigned codes of `ort_cpu`:

```python docs-test:skip
import onnxruntime as ort

options = ort.SessionOptions()
options.add_session_config_entry("session.qdqisint8allowed", "1")
session = ort.InferenceSession("vit_w8a8.onnx", options, providers=["CPUExecutionProvider"])
```

On x86 CPUs with AVX2 or AVX-512 but without VNNI, ONNX Runtime's integer kernels can saturate on the signed weights of
such a model. The session option `session.x64quantprecision` set to `"1"` avoids that for weights stored as constants of
the graph, not for a weight that a `lax.map` or `lax.scan` body closes over. `ort_cpu` needs neither option.

At opset 21 or later, ONNX Runtime 1.27 to 1.32 can refuse to load an `onnx_qdq` model with
`output_dtype INT8 does not match y_zero_point type UINT8`
([microsoft/onnxruntime#34457](https://github.com/microsoft/onnxruntime/issues/34457)), for example when a max pooling
has a quantized input. `session.qdqisint8allowed` avoids the error, and so does `opset=20` for 8-bit models.

## Attention implementation and low-precision compute layers

`with_attention_implementation(model, "cudnn")` switches attention to NVIDIA cuDNN's fused kernel, which ONNX export
cannot lower (`validate_onnx_profile` flags it offline). Switch a model back to `"xla"` before exporting; parameters do
not change.

Similarly, active low-precision hardware compute layers (`ComputeLinear`, created by `meristax.quantize.prepare_compute`
or loaded from a compute checkpoint with `compute=True`) fail closed in `validate_onnx_profile`
(`OnnxProfileIssue(code="compute_layer")`, without importing `lignax`), `export_onnx`, and `verify_onnx`. Call
`meristax.quantize.strip_compute(model)` first to restore plain `eqx.nn.Linear` modules zero-copy (preserving any frozen
`QArray` weights for `"plain_onnx"` or `"onnx_qdq"` export):

```python docs-test:requires=jax2onnx,onnx,onnx_ir,onnxruntime
import lignax.compute as lc

exportable = with_attention_implementation(model, "xla")
assert mxonnx.validate_onnx_profile(exportable, profile="plain_onnx", opset=18).ok

comp_model = mxq.prepare_compute(
    exportable,
    mxq.compute_plan(exportable, lc.presets.fp8_rowwise, min_in_features=16, min_out_features=16),
    backend="emulated",
)
comp_report = mxonnx.validate_onnx_profile(comp_model, profile="plain_onnx", opset=18)
assert not comp_report.ok and {issue.code for issue in comp_report.issues} == {"compute_layer"}

stripped = mxq.strip_compute(comp_model)
onnx_proto = mxonnx.export_onnx(
    stripped,
    extract,
    inputs=[("B", 3, 32, 32)],
    opset=18,
)
```

See [Performance](performance.md) for when the cuDNN kernel helps.

## Model coverage

The test suite (`tests/interop/test_onnx_export.py` and `tests/interop/test_onnx_quantized.py`) exports a tiny instance
of every registered model family through `mxft.extract_features`, batched with `jax.vmap`, and checks ONNX Runtime
outputs against JAX:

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
  fails at export. `lanczos3` and `lanczos5` do not export. The PyPI 0.20.0 wheel with ORT 1.32 passes the
  [resize cases](../tests/interop/test_onnx_export.py), including the cubic and antialias regressions tested there.
- Training-mode calls (`inference=False`) and traced `inference` values do not export, because they stage PRNG
  operations.

## Export EmbeddingGemma 2 modularly

A full `float32` `EmbeddingGemma2` graph (~2.77 GiB) exceeds protobuf's 2 GiB single-file limit, and opset-18 `Conv`
does not support `bfloat16`. Export `EmbeddingGemma2` in `float32` (or as a converted quantized checkpoint) with
`implementation="xla"` as three modular seams—`encode_vision`, `encode_audio`, and `encode_with_embeds` (or
`encode_text` alone for text-only deployments)—so each `.onnx` graph stays modular and runs in ONNX Runtime without
host-side splicing code:

```python docs-test:requires=jax2onnx,onnx,onnx_ir,onnxruntime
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


def encode_text_batch(m, input_ids, attention_mask):
    return jax.vmap(lambda ids, msk: m.encode_text(ids, msk, truncate_dim=8, inference=True))(
        input_ids, attention_mask
    )


eg2_onnx = mxonnx.export_onnx(
    eg2,
    encode_text_batch,
    inputs=[jax.ShapeDtypeStruct((1, 8), jnp.int32), jax.ShapeDtypeStruct((1, 8), jnp.bool_)],
    opset=18,
    input_names=["input_ids", "attention_mask"],
    output_names=["embeddings"],
)
sample_ids = np.array([[2, 4, 5, 6, 1, 0, 0, 0]], dtype=np.int32)
sample_mask = np.array([[True, True, True, True, True, False, False, False]], dtype=bool)
eg2_report = mxonnx.verify_onnx(eg2_onnx, eg2, encode_text_batch, [(sample_ids, sample_mask)])
assert eg2_report.opt_off_vs_jax[0].max_abs_diff < 1e-4
```

For full pretrained float or quantized checkpoints, use the maintainer CLI
(`models/export_embeddinggemma2_onnx.py --output-dir ... --profile auto --opset 18 --verify-ort`), which builds atop
`meristax.onnx`, validates profiles and opsets, spills >2 GiB weights automatically to `.onnx.data`, and runs dual-pass
ORT CPU verification.

Keep the CLI default `--batch-size 1` or specify another fixed size with the published 0.19.0 and 0.20.0 wheels. The
[symbolic batch tests](../tests/interop/test_onnx_export.py) expose padding failures in the text, audio and fusion paths
and a runtime shape error in the video loop. All six miniature dynamic-batch cases pass on the
[local build](designs/04-activation-quantization-and-onnx.md#65-cpu-qualification). Verify the intended batch sizes on
your exported graphs.

For how the test inventory is organized, see [Testing](testing.md).
