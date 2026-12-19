# Public API map

| Need                            | Entry point                                                        | Contract                                                                          |
| ------------------------------- | ------------------------------------------------------------------ | --------------------------------------------------------------------------------- |
| Discover variants               | `meristax.catalog.list_models`                                     | [Catalog and metadata status](../model-catalog.md)                                |
| Load local or published weights | `meristax.from_pretrained`, `meristax.from_pretrained_with_state`  | [Checkpoint reconstruction](../../how-to/checkpoints.md)                          |
| Describe trainable leaves       | `meristax.finetune.prepare_finetune`                               | [Generated signatures and defaults](finetuning/index.md)                          |
| Check a quantized model         | `meristax.quantize.compare_ptq`, `meristax.quantize.call_resolved` | [Reloaded comparisons](../../how-to/quantization.md#compare-reloaded-checkpoints) |
| Verify a serving graph          | `meristax.onnx.verify_onnx`                                        | [Export profiles](../../how-to/export.md)                                         |

Use the [modality guides](../../how-to/index.md) for model constructors and feature endpoints. The
[stability policy](../stability.md) identifies provisional surfaces.
