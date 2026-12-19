# Comparing post-training quantization recipes

- **Author:** Meristax contributors
- **Status:** Implemented for JAX weight-only checkpoints
- **Date:** 2026-12-18

______________________________________________________________________

## Overview

`meristax.quantize.compare_ptq` answers a narrow question. Given the same model, workload, calibration rows and
evaluation units, how much quality and space does each of four reproducible builds cost? A trial is the directory a user
can reload. Its predictions and its measured resource use come from that directory. The default comparison makes no
deployment decision.

[Calibration and PTQ](05-calibration-and-ptq.md) defines how weights are fitted.
[Weight and adapter identity](03-core-qat-and-qlora.md) defines what can be reloaded.
[ONNX qualification](04-activation-quantization-and-onnx.md) is a separate measurement for a different artifact and
runtime. [Quantization](../how-to/quantization.md) gives a quick start.

## The Problem

A high feature cosine can accompany a large drop against a frozen retrieval index. Rebuilding the index changes the
task. Selecting the best noisy result and reporting an unadjusted interval on the same data also overstates the
evidence. File size, device buffers and kernel choice can disagree even for identical logical weights.

## Goals

- Give engineers a bounded, inspectable baseline comparison with a cheap W8 control. Preserve the existing single-recipe
  API.
- Let researchers reuse exactly the same fit and evaluation units to examine solver choices, exclusions and
  interactions. Preserve failed attempts and separate screening from confirmation.
- Keep one fitted model live at a time. Make the test for quality degradation independent of accelerator arithmetic.

## Non-Goals

No adaptive search, automatic recovery, hidden split, corpus download or hardware guarantee. Users own the sampling unit
and the meaning of a metric. The built-in statistic covers the equally weighted mean of independent paired outcomes. Use
a separate paired study for corpus-level ratios, dependent units or non-additive metrics.

## Open Questions

How often does an allocation beat both uniform grouped controls at equal realized bytes and latency across independent
tasks? What sample size powers the smallest required slice? Which execution providers preserve ranking at the chosen
dimensions? A different target needs a new measurement.

## Critical User Journeys (CUJs)

1. An engineer supplies a floating classifier and labeled evaluation units, inspects all four checkpoint directories and
   repeats inference on the chosen one. A model over the hard limit cannot qualify.
1. A retriever maintainer freezes the corpus, distance, index digest, encoder and tie rule. The maintainer confirms at
   most one candidate and separately measures the cost and benefit of rebuilding the index.
1. A researcher compares RTN proxy damage with fitted damage. Every local score is checked against an explicit replay.
   Refit the combined plan and measure its downstream effects on independent examples.

## Technical Plan (Architecture)

### Trial identity and ownership

[The driver](../../src/meristax/quantize/_compare.py) applies `eqx.nn.inference_mode` to the floating reference before
hashing, evaluation and fitting. It uses that model as the reload template for every trial. Supply the same batched
forward function for all three stages. Control any randomness in the workload separately. The comparison seed controls
the paired bootstrap.

| Recipe in menu order | Method           | Grid and scale layout                                   |
| -------------------- | ---------------- | ------------------------------------------------------- |
| `w8_rtn`             | Round to nearest | Signed −127…127, per output                             |
| `w4_gptq`            | GPTQ             | Signed −7…7, per output                                 |
| `w4_gptq_g128`       | GPTQ             | Signed −7…7, per output and group of 128 input features |
| `w4_gptq_g64`        | GPTQ             | Signed −7…7, per output and group of 64 input features  |

All four use FP32 scales and disable bias correction. GPTQ uses activation order and 1% initial damping. Selection
requires a linear input width or per-filter convolution fan-in of at least 64 and excludes tagged heads and embeddings.
The two groupwise recipes require exact divisibility on the last axis and skip convolution kernels. In `w4_gptq`,
selected grouped convolutions fall back to RTN because input Hessians are unavailable for them. Exclusions remain in the
model and in whole-model costs. Inspect `trial.provenance` for the actual topology, solver settings and per-weight
methods. The fallback count includes execution-route changes as well as solver fallbacks.

Use a new directory. With `calibration=[]`, GPTQ entries are `unsupported` and W8 can still run. A `ValueError` during
fitting records a `failed` trial. Invalid evaluations or measurements, I/O errors and integrity failures abort the run.
A partial directory can remain. The driver fits one candidate at a time, saves it, then verifies file sizes and a
SHA-256 digest of the mapping from filenames to file hashes before each reload. Keep the report outside the checkpoint
directories. Persist `report.to_dict()` for all development results and any confirmation. Only the comparison-level
protocol can include the digest of the holdout IDs, which become known after the artifacts are written.

`PTQComparison.from_dict` restores nested trials, group scores and any confirmation from a trusted report. It checks the
mode and ordered menu against the protocol and repeats the cost and confirmation decision using the recorded statuses.
The holdout result must name the same checkpoint and match its size and digest. Authenticate the report separately. A
checkpoint inventory cannot validate the source of the expected hashes or the truth of the measurements.

`trial.load_weights(model, directory=...)` repeats the same file check before inference. Pass a model template with the
original architecture. `comparison.load_selected(model, directory=...)` also requires a positive decision. The
[offline image classifier](../../examples/finetuning/quantized_classifier.py) demonstrates the full path. Eight Auxinax
updates train only the head. Separate seeded streams supply 128 training, 256 calibration, 512 screening and 2,048
confirmation images. On CPU with JAX 0.11.2, W4 G128 was the smallest survivor under 20 KiB. It lost ten correct
predictions and gained nine, scoring 1,939/2,048 against 1,940 for float. Its one-sided 95% upper bound on the drop was
0.00426, below the declared 0.01. This checks the decision procedure on synthetic stripes.

To stress the same decision on a [ViT](https://arxiv.org/abs/2010.11929), give each image a channel axis. Use seed 42,
four 8 × 8 patches, width 128, two blocks of four heads each, no class or register tokens, mean pooling and a two-class
head. Freeze the encoder in inference mode. Train the head with 32 full-batch AdamW updates at 0.003 with no decay. Keep
the same four splits, menu and tolerance. Set the file limit to 512 KiB. On CPU with JAX 0.12.1, per-output W4 GPTQ won
the screen on size. It scored 1,903/2,048 against 1,901 for FP32, with three gains, one loss and an upper drop bound of
0.000867. Five fresh processes per artifact reproduced the 512 screening logits exactly.

The W4 checkpoint occupied 275,314 bytes against 470,230 for W8 and 1,627,171 for FP32. Both quantized trees had a
declared resident size of 453,128 bytes. On a Ryzen 9 9950X3D, batch 32 median CPU latencies were 0.579, 0.562 and 0.536
ms respectively. The size win alone does not establish a faster inference path.

The protocol records digests of ordered split IDs and sorted group memberships, calibration shapes, versions, devices,
backend, matmul precision, inference mode, a source weight digest, callable names and the decision settings. Record
immutable data revisions, preprocessing, implementation versions, validity rules, runtime settings and index metadata
via `provenance`. IDs do not identify data contents. See
[hashing the actual inputs](../how-to/calibration.md#record-the-inputs-used) for a bounded check including masks. Pass
model construction settings in `model_config`.

| Measurement                 | Scope                                                                                                      |
| --------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `fit_seconds`               | Synchronized quantization, including compilation incurred there. Excludes saving, loading and evaluation.  |
| `logical_packed_bytes`      | Estimated canonical packed payload of the fitted tree.                                                     |
| `resident_bytes`            | Array payload in the fitted tree's declared representation. A compiler can pack or replicate these values. |
| `serialized_artifact_bytes` | Total size of top-level checkpoint files, including metadata and provenance.                               |

`max_file_bytes` vetoes an oversized trial before reload. Use `measure` once on the reloaded candidate before
development scoring, with a fixed unlabeled workload and consistent units. Limits and measurements use nonempty string
keys and finite, nonnegative, unmasked real scalars. Reject booleans, complex numbers, vectors and missing required
measurements. Compare integral values as integers so a one-byte overrun above 2⁵³ remains visible. Exceeding any
declared `limits` marks the trial `over_budget` even in exploratory mode. No measurements are repeated on holdout.
Report compiler buffers, provider allocations, peak load memory and measured throughput separately.

### Splits and decision rules

Run `compare_ptq` and `score_fitted` in one JAX process. Local devices can share the workload. Multiple processes would
check unit IDs independently, pool potentially overlapping calibration rows and write competing results.

Provide replayable sequences of `PTQBatch(ids, inputs, targets)`. Targets are optional. Each batch needs at least one
array input with as many leading rows as IDs. Read each split once into a tuple of batches with immutable ID tuples.
Keep all other inputs and target ordering aligned. The inputs and targets are borrowed, so do not mutate them between
replays. Capture the holdout only after selecting and verifying a finalist. Supply one nonempty string ID per
independent unit, globally unique across calibration, evaluation and confirmation. Aggregate repeated views, frames or
utterances within a unit first. Different names for correlated observations cannot be detected. The caller must lock the
holdout across runs. Check all inexact forward outputs, including Python scalars and NumPy BF16 arrays, for nonfinite
values before calling the metric. A reduction such as `argmax` can otherwise hide invalid logits. Return one finite real
number per ID, exactly 0 or 1 for binary outcomes. Remove masked units and their IDs before comparison. Reject complex
results and lossy casts to float64. Two distinct integer counts above $2^{53}$ can otherwise yield zero paired drop.
Copy each batch's scores before invoking the next metric, since callbacks may reuse a buffer. Snapshot model settings
and provenance as finite JSON before fitting.

Define drop as reference minus candidate when larger is better. Reverse it for a loss. For binary correctness, a gain
has drop −1 and a loss has drop +1. For a margin m, pass when the one-sided upper bound is at most m. Fail on a lower
bound greater than m. Overlap is inconclusive.

| Mode         | Rule                                                                                                                                                                                                                              |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `compare`    | Report individual bounds descriptively. Select nothing.                                                                                                                                                                           |
| `fixed_menu` | Divide one-sided alpha by four, including failed trials. Pick the smallest passing serialized artifact, breaking exact ties by menu order.                                                                                        |
| `two_stage`  | Screen on development with drop + κ × standard error ≤ m. Pick one survivor by the same cost rule. Invoke the holdout factory once, then apply single-candidate bounds on that independent split. Stop on failure or uncertainty. |

Only decision modes accept and require a nonnegative `max_quality_drop`. The aggregate and every primary group must pass
together. The same one-sided level applies to each component of that joint claim. Missing required groups or unavailable
bounds prevent qualification. The development screen also requires an estimated standard error and defaults to κ = 1. In
decision modes, each monitoring bound uses α divided by the product of the predeclared number of monitoring groups and
the number of candidates sharing the split. Count all four on fixed-menu and development data, including failed trials.
Count one on the independent holdout. A monitoring lower bound above m vetoes a candidate. Missing or sparse monitoring
slices provide no assurance. Predeclare independent claims and adjust across separate metrics outside this single-metric
API. A dataset used for exploratory tuning cannot be recycled for a confirmatory claim.

Require a callable `forward` and `metric` before writing any trial. Require a callable holdout factory for `two_stage`
and reject it for other modes. With no survivor the holdout stays closed. Otherwise re-verify and reload the chosen
artifact before opening the holdout. Evaluate it and the reference on the same independent units. Confirmation has no
second attempt and no refit. A failed or inconclusive result leaves `selected` unset. No inference randomization or
resampling can replace that independent comparison.

### Uncertainty and numerical references

[Paired scores](../../src/meristax/quantize/_paired.py) invert
[Tango's matched-pair score](https://pubmed.ncbi.nlm.nih.gov/9595618/) with the
[PropCIs orientation](https://search.r-project.org/CRAN/refmans/PropCIs/html/scoreci.mp.html). With n pairs and critical
value z, all agreements give limits ±z²/(n+z²). All losses give [(n−z²)/(n+z²), 1]. Reflect for gains. Use float64 and
bisect both sides from the observed drop. With 512 agreements the one-sided 95% upper limit is 0.00525649. A tolerance
of 0.005 remains inconclusive.

For continuous paired means use 10,000 seeded percentile resamples of the independent differences, in bounded chunks.
Compare with [SciPy paired bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
Constant differences, coincident quantiles, fewer than 20 units or fewer than ten expected draws in the adjusted tail
produce no bounds. These are implementation safeguards. A pilot power study still determines whether each real group has
enough support. Neither approximate interval has a universal coverage guarantee.

For planning, let τ be the expected fraction of discordances, Δ the true drop and β the tolerated miss probability. With
Δ < m, a normal approximation needs about (z₁₋α + z₁₋β)²(τ − Δ²)/(m − Δ)² units. With τ = 0.10, zero drop and 512 pairs,
nominal one-sided 95% precision is about 0.023. Plan development and confirmation separately. Include overlap,
correlated errors and sparse events in pilot simulations.

### Independent controls

[The paired simulation](../../benchmarks/paired_quality.py) uses a common baseline with 80% accuracy. Candidates in
increasing synthetic cost order have discordance rates of 0.20, 0.10, 0.06 and 0.02. On 60% of units they share a
uniform draw for flipping the baseline outcome. The remaining draws are independent conditional on that outcome. The
fixed menu uses 1,024 units. The two-stage design uses 512 per stage. With `--trials 10000`, seed 7, one-sided α = 0.05,
margin 0.005 and κ = 1, the observed frequencies were

| Population and event                             | Fixed menu | Two stages | Fixed menu with groups | Two stages with groups |
| ------------------------------------------------ | ---------: | ---------: | ---------------------: | ---------------------: |
| All drops at the margin, any candidate qualifies |      3.93% |      1.98% |                  0.39% |                  0.19% |
| All drops 0.0055, any candidate qualifies        |      3.28% |      1.53% |                  0.31% |                  0.14% |
| Mixed drops, a truly safe candidate qualifies    |     15.17% |      5.84% |                  0.99% |                  0.29% |

Mixed drops start at 0.0055, 0.002, 0.001 and 0. With `--groups` a required slice covers 20% of units and a monitoring
slice covers 8%, overlapping on 4%. The second candidate loses another 0.02 on the monitoring slice in the mixed
setting. The simulation defines safety by true drops strictly below the margin on all required populations. It charges
the floating fallback cost both for an unsafe choice and for abstention. These frequencies depend on the simulated
population and cost ordering.

With `--scipy`, SciPy 1.17.1 matched the paired bootstrap within 1e-12. Independent root finding on the
[PropCIs cell equation](https://github.com/cran/PropCIs/blob/0.3-0/R/scoreci.mp.R) agreed to 4.83e-13 on eight fixtures.
With `--propcis`, R 4.6.1 and PropCIs 0.3-0 gave endpoints within 9.85e-8 of the implementation, including the two count
orientations, all concordant and all discordant cases. The benchmark records the versions, paired counts and both limits
from `scoreci.mp`. Its two-sided 90% interval uses the same critical value as the one-sided 95% limit.

An independent check can avoid the quadratic formula entirely. At each reported drop δ, maximize the trinomial
likelihood for gain, loss and agreement probabilities `t`, `t + δ` and `1 − 2t − δ`. Bisect the derivative on
`[max(0, −δ), (1 − δ)/2]` and evaluate the standardized score at that fit. Across all feasible count tables with 1 to 32
pairs and 55 larger cases through one million pairs, the largest absolute difference between the score magnitude at an
interior endpoint and the target critical value was below `1.4e-9`. This check used one-sided tail probabilities 0.1,
0.05, 0.01 and 0.05/24. It measures numerical accuracy only.

### Encoder benchmark

[The encoder control](../../benchmarks/ptq_comparison.py) validates a floating DINOv2 CLS token against a fixture, then
uses RGB CIFAR-10 images resized to 112 × 112 with bicubic interpolation and ImageNet normalization. Calibration uses
training rows 0 through 63. Freeze the floating index on the next 512 rows and compare the first 512 test queries by
cosine 10-nearest-neighbor voting. Break equal similarities in corpus order and class vote ties by the lowest class
index. Rebuilding the index with a quantized encoder is a separate descriptive result. None of these measurements
selects a recipe. The [GPU replay protocol](../research/performance.md#quantized-encoder-comparison) fixes the matmul
precision and XLA choices. Keep the actual checkpoint and index digests with every score. Sequential GPTQ can amplify
small floating-point changes in the first block into different rounding decisions in later blocks.

The image benchmark saves `index.npz` with normalized document vectors and labels. It binds the file hash and embedding
hash to the report. With `--use-saved-index`, the ONNX benchmark checks both as well as the labels from the pinned
dataset. Its default CPU control regenerates the index and reports that digest separately.

`--rank` additionally compares RTN proxy damage and in-sample GPTQ damage for W4/W8 linear candidates. For each table
the LP hull allocator targets 4.25 and 4.5 bits per selected weight element, accounting separately for the unchanged
payload. Refit each combined plan with GPTQ, check the whole-model packed bound and profile that in-memory model. These
are exploratory fits. They have no checkpoint-size or confirmation result.

`--restore` runs the [independent group checks](05-calibration-and-ptq.md#ranking-controls) on the same corpus and
queries. Use the fixed-moment W4 baseline printed by that option for comparisons because it includes bias correction.
Read the `packed_bytes` field when comparing models with different numbers of floating weights.

## Alternatives Considered

- A single universal W4 default hides the effects of group size, calibration data and index compatibility.
- Searching many configurations against the final split biases the decision. Use local fitted scores only on fit or
  dedicated ranking data. Keep adaptive search outside the comparison API.
- One quality threshold for every task ignores baseline variance and available support. Require an explicit tolerance
  for decisions.

## Risks & Mitigations

An orthogonal rotation preserves within-student pairwise similarities and can invalidate a frozen teacher index. Use
fixed teacher documents or coordinate loss after truncation and FP32 normalization. For multilingual retrieval report
the required language slices at every supported dimension. Store separate deployment identities when the corpus changes.
Kernel fusion and rounding can change nearest neighbors, so repeat scoring on the serving process.

## Non-Functional Requirements

- [Tests](../../tests/quantize/test_compare.py) cover all count triples through n = 16, reflection, analytic endpoints,
  bootstrap uncertainty, missing groups, budget vetoes and a holdout that cannot be retried.
- Profile reloaded menu checkpoints and optional allocation fits on 16 device-resident images. Record lowering and
  compilation, one warm-up, then 50 synchronized calls for p50, p95 and throughput. Record compiler argument and
  temporary bytes separately. Compilation in this process can reuse caches. Use isolated runs for cold-start costs and a
  device profiler for peak memory. Keep timings out of portable unit tests.
- A quality claim belongs to one data split, metric, artifact and runtime configuration. Bind those together when
  archiving a report.

## Additional Resources

[Yuan et al.](https://arxiv.org/abs/2303.13003) study worst-case degradation under PTQ. This motivates reporting
regressions by group even when the average improves. The paired intervals and decision rules above are separate
statistical choices.

[GPTQ paper](https://arxiv.org/abs/2210.17323) and [implementation](https://github.com/IST-DASLab/gptq),
[Bonferroni simultaneous inference](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm),
[DINOv2](https://arxiv.org/abs/2304.07193), [registers](https://arxiv.org/abs/2309.16588),
[reference implementation](https://github.com/facebookresearch/dinov2),
[timm checkpoint](https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m/tree/c04b5193082a8d5b0c4856c7937384a48136c5de)
and [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).

## Future Improvements

Consider a wider menu only after comparisons at matched cost on multiple tasks. Before extending the built-in statistic,
verify coverage against independent implementations and a simulator that reproduces the intended sampling design.

### Adaptive search and restoration

[OpenVINO accuracy control](https://docs.openvino.ai/2026/openvino-workflow/model-optimization-guide/quantizing-models-post-training/quantizing-with-accuracy-control.html)
can restore selected operations to higher precision with [NNCF](https://github.com/openvinotoolkit/nncf).
[AIMET](https://qualcomm.github.io/aimet-pages/releases/latest/techniques/mixed_precision/amp.html)
[searches precision assignments](https://github.com/qualcomm/aimet), and [HAQ](https://arxiv.org/abs/1811.08886) uses
[hardware feedback](https://github.com/mit-han-lab/haq). The
[encoder restoration results](05-calibration-and-ptq.md#ranking-controls) show why a better local score is insufficient.

Reconsider automatic search only if it improves held-out quality at the same measured resource limits and search time as
the fixed menu. Count failed builds, compilation, reload and validation against a declared trial and time budget. On a
tiny menu, enumerate every feasible plan and report the gap to the best. Reject over-budget artifacts after reload. Keep
adaptive choices on development data and confirm one locked artifact on independent units.
