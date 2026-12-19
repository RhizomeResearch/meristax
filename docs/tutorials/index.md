# Tutorials

Use a tiny model first. You can check shapes, masking and checkpoint identity on a CPU before choosing a larger model.

1. [Run a classifier](../getting-started.md). Compile an unbatched vision transformer and compare it with a batched
   call.
1. [Train from scratch](train-from-scratch.md). Build a full plan, take gradient steps and check error on held-out
   inputs.
1. [Adapt a backbone with LoRA](lora.md). Choose target projections, train adapters, reload the delta and merge for
   inference.
1. [Score a retrieval gallery](retrieval.md). Mask padding, preserve pair IDs and verify ranking before changing
   precision.
1. [Quantize weights](../how-to/quantization.md#quick-start). Check a packed checkpoint against a floating baseline.

For a new task, start from a [complete script](../../examples/README.md) and change one part at a time.
