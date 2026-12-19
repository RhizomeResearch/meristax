# export qualification

These supplemental checks use the setup in the [guide](../../how-to/export.md). Run live examples with the opt-in test
documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Verify a four-bit linear layer on CPU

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

## Run on ONNX Runtime integer kernels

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

## Run on ONNX Runtime integer kernels

```python docs-test:skip
import onnxruntime as ort

options = ort.SessionOptions()
options.add_session_config_entry("session.qdqisint8allowed", "1")
session = ort.InferenceSession("vit_w8a8.onnx", options, providers=["CPUExecutionProvider"])
```
