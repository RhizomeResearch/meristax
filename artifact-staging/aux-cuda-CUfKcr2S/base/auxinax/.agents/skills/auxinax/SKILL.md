---
name: auxinax
description: Use for Auxinax training plans, optimizer routing, accumulation, QAT, precision and checkpoint restoration.
---

# Auxinax

- Use `auxinax.training` for plans trained from scratch or adapted from checkpoints. Optimize only `plan.trainable`.
  Initialize optimizer state after partitioning and inspect the compiled group table. Verify matrix routing for
  convolutional and higher-rank leaves. Unspecified layouts may send them to the AdamW fallback. See
  [routing](https://docs.rhizome-labs.com/libraries/auxinax/concepts/optimizer-routing.md).
- Count committed updates with `update_with_status` and `status.update_applied`. A finite loss can produce nonfinite
  gradients. A completed accumulation window can be discarded. Skip batches with no valid targets explicitly because a
  zero gradient still permits weight decay.
- Pass `plan.frozen` through the outermost JIT to composite steps and exclude it from donation. Keep dynamic feasibility
  projection on the bundle. Use its update application path when writing a custom loop. Direct `auxinax.apply_updates`
  needs a fresh key for stochastic rounding or explicit `stochastic=False` for deterministic updates. See
  [training steps](https://docs.rhizome-labs.com/libraries/auxinax/how-to/training-steps.md) and
  [precision](https://docs.rhizome-labs.com/libraries/auxinax/how-to/precision.md).
- Keep optimizer parameters separate from EMA, SWA and Schedule-Free evaluation views. Pair model and optimizer
  checkpoints by identity. Restore the complete `TrainState`, including pending accumulation, masters, counters and RNG
  streams. Verify the next update against uninterrupted training. See
  [checkpoints](https://docs.rhizome-labs.com/libraries/auxinax/how-to/state-and-checkpoints.md) and the
  [tested resume example](https://gitlab.com/rhizome-labs/public/auxinax/-/blob/main/examples/training/low_precision.py).

Use the `rhizome` orchestration skill for cross-library training and permission-gated issue reports.
