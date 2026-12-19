# Research workflows

Start with a fixed set of example IDs, a baseline checkpoint and a held-out evaluation split. Record the model and
optimizer settings along with seeds and committed updates. A change in the calibration samples can change the comparison
as much as a change in algorithm.

| Question                             | Experiment                                                                   | Hold fixed                                                      |
| ------------------------------------ | ---------------------------------------------------------------------------- | --------------------------------------------------------------- |
| Does probing reduce feature drift?   | [Linear probing then fine-tuning](lpft.md)                                   | Split, training budget, backbone initialization                 |
| Is the adapter enough?               | [Regularization](regularization.md) and [merging](model-merging.md)          | Target modules, source checkpoint and evaluation views          |
| Can a smaller model recover?         | [Quantization recovery](quantized-recovery.md)                               | Teacher, calibration and final confirmation set                 |
| Does a faster step improve training? | [AdamW measurements](adamw-performance.md) and [performance](performance.md) | Precision, device count, synchronization and successful updates |

Consult the [primary references](references.md) and [method defaults](../reference/method-defaults.md) before claiming a
reproduction. The offline examples exercise API behavior. The benchmark tables describe individual hardware and data
configurations.
