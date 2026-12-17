# Recover a quantized classifier or retriever

Start with the cheapest post-training quantization (PTQ) candidate that meets your evaluation budget. Keep it as a
baseline. If it misses your quality target, try fitting only its scales. Compare adapters and full quantization-aware
training (QAT) if you need more capacity. Choose on held-out data after saving and reloading the deployment artifact.
For retrieval, [check the existing document index](#check-a-frozen-retrieval-index) before considering a rebuild.

## Run the offline classifier example

The [recovery script](../../examples/finetuning/quantized_recovery.py) uses a tiny random classifier, one frozen teacher
and a single asymmetric INT4 grid. It needs the optional Auxinax installation. With all three source checkouts side by
side, run these commands from the Meristax checkout in a shell with the JAX runtime libraries available.

```bash
uv venv .venv-recovery
uv pip install --python .venv-recovery/bin/python -e . -e ../lignax -e ../auxinax
.venv-recovery/bin/python examples/finetuning/quantized_recovery.py
```

The script uses a temporary directory. To keep the model directories, checkpoint and adapter delta, call `compare(path)`
with a fresh `pathlib.Path`. Use a separate directory for each seed. The printed logit errors measure agreement on
sixteen unseen examples. They exercise the comparison protocol. They cannot establish a winning method for a trained
classifier.

| Candidate     | What moves                                                                                            | Artifact to evaluate                               |
| ------------- | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| PTQ           | Nothing. Round once with the initial per-block ranges.                                                | Converted INT4 model                               |
| Fixed codes   | FP32 scales via [fixed-code tuning](../quantization.md). Integer weights and zero points stay frozen. | `mxq.freeze_codes` output                          |
| Adapter       | Rank-two LoRA factors with the PTQ base frozen                                                        | Delta reloaded onto the exact PTQ base             |
| Immediate QAT | Latent weights, bias, scales and zero points from the first update                                    | `lignax.convert` output                            |
| Delayed QAT   | One floating update, then the same QAT recipe with freshly fitted ranges                              | Converted model and its independently resumed copy |

## Keep the comparison fair

The teacher runs once in FP32 outside differentiation. Cache stopped logits on the same inputs and use
`softmax_cross_entropy_with_logit_targets` for [distillation](https://arxiv.org/abs/1503.02531). Each student gets the
same eight training microbatches in order, two per accepted AdamW update. Two separate microbatches exercise the failure
path and never contribute to a committed update. The fixed-code path illustrates the end-to-end parameter stage of
[EfficientQAT](https://arxiv.org/abs/2407.11062) and its [implementation](https://github.com/OpenGVLab/EfficientQAT).
The adapter comparison follows [LoRA](https://arxiv.org/abs/2106.09685) on a frozen quantized base.

For a real classifier, retain the floating weights that produced your selected PTQ result. Use that result directly for
fixed codes and adapters. For full QAT, check that the initial hard conversion reproduces the intended fitted grid. A
fresh min/max fit can lose a GPTQ correction. Compare the reloaded PTQ model and recovery candidates on the same
validation set. Keep a separate test set for the final choice. For retrieval, check normalized feature and pairwise
similarity errors on held-out pairs as well as task recall. Measure peak device memory in a fresh process per candidate.
Report teacher time separately, include compilation and conversion in time to target, and exclude the duplicate replay
from training throughput.

## Resume at a clean boundary

At the float-to-QAT transition, finish the window, prepare the current weights and rebuild the fine-tuning plan. Use
`axft.transfer_optimizer_state` to continue the schedule. The example preserves the compatible bias history, starts
fresh moments for new quantizer parameters and prints the transfer report. It initializes FP32 masters from the new
visible student. Verify reset paths and compare against a fresh optimizer if your policy shares clocks. The
[Auxinax integration guide](with_auxinax.md) explains how to pass the frozen model through the step.

The example sets latent decay to zero, uses rate multipliers of 0.5 for scales and 0.25 for zero points, and freezes
both after three **accepted** updates. These settings make the transition observable in four updates. Choose your own
horizon on validation data. The optional [dynamic projection](../quantization.md) receives the frozen tree with each QAT
step.

After two accepted updates, save the complete prepared student and Auxinax step state. The student's `student.eqx` file
includes the frozen base scales fitted after warmup. Saving only the trainable leaves would lose these scales. Bind the
pair with a digest of the student file. Load it into a fresh template, rebuild the fine-tuning plan and optimizer, then
restore with the expected update count and explicit size limits. Check both the combined model and the complete step
state against their values at save time. The example injects a finite loss whose FP16 gradient overflows on the last
microbatch before the freeze. Both trajectories must retain their parameters and successful count, halve the loss scale,
then commit the next clean window. Check the subsequent frozen quantizers and compare reloaded hard logits. The
[integration tests](../../tests/quantize/test_recovery.py) also train BF16 LoRA factors through a packed NF4 embedding
lookup and verify equivalent predictions after reloading the delta on an unpacked base.

For larger runs, save the input cursor, model configuration, training configuration and any frozen model dependencies
with the checkpoint. Resume with fresh data after a rejected window. Keep [QLoRA](https://arxiv.org/abs/2305.14314)
adapters separate from quantized weights. See [the adapter guide](lora.md) and
[reference implementation](https://github.com/artidoro/qlora).

## Test recovery on a trained MobileNet

The [recovery benchmark](../../benchmarks/mobile_recovery.py) starts from the float checkpoint produced by the
[MobileNetV3 CIFAR-10 control](../designs/04-activation-quantization-and-onnx.md#66-mobile-convolution-coverage). Use
that checkout, dataset snapshot and dependencies with the target JAX backend. Set `OUTPUT` to the completed control's
output directory, `HUB` to the dataset cache and `RECOVERY` to a new directory. Each arm gets a fresh process. On the
same CUDA stack the following settings fix kernel selection and preserve the common starting grid.

```bash
export XLA_FLAGS='--xla_gpu_autotune_level=0 --xla_gpu_exclude_nondeterministic_ops'
export JAX_ENABLE_COMPILATION_CACHE=false
for arm in ptq fixed immediate delayed
do
  python -m benchmarks.mobile_recovery "$OUTPUT/float/checkpoint" "$RECOVERY" "$arm" --hub "$HUB" || exit 1
done
```

All arms start with the same per-output W4 grid and MSE-calibrated per-tensor A4 grid. The fixed-code arm updates scales
at a learning rate of 0.00002 and checks every weight code. QAT uses a learning rate of 0.0001, a fivefold multiplier on
[LSQ](https://arxiv.org/abs/1902.08153) scales and latent weight projection. The delayed arm trains in float for 16
updates, recalibrates and carries over matching Adam slots. The global clock continues, so both QAT arms freeze their
grids after update 48. This adapts the [delayed QAT example](https://pytorch.org/blog/quantization-aware-training/) to a
short encoder run. All three students take 64 AdamW updates without weight decay, with two microbatches of 16 per
update. The objective equally weights cross-entropy and temperature-two distillation with a factor of four on the
latter.

Rows 8,448–8,703 of the training file calibrate the activation grid, 8,704–10,751 train the students and 10,752–12,799
are for development. Do not select or change candidates using confirmation data. Once all four hard checkpoints are
saved, run the fixed menu once. The command checks checkpoint and source hashes before evaluating.

```bash
python -m benchmarks.mobile_recovery "$OUTPUT/float/checkpoint" "$RECOVERY" confirm --hub "$HUB"
```

The confirmation rows are 12,800–20,991. Exact image duplicates of earlier rows are excluded. All 8,192 remained in this
run. Each candidate must stay within one accuracy point of float. A recovery claim also requires improvement over PTQ.
Both criteria must hold for the same candidate, using
[one-sided paired score bounds](../designs/08-recipe-comparison.md) at $0.05/4$ per candidate. The original float
checkpoint occupied 6,126,564 bytes. Each reloaded W4A4 checkpoint occupied 1,352,896 bytes. These measurements cover
JAX predictions and stored size. They do not establish native W4A4 execution.

| Arm           | Development top-1 | Confirmation top-1 | Gains / losses vs float | Upper bound on loss vs float | Upper bound on loss vs PTQ |
| ------------- | ----------------: | -----------------: | ----------------------: | ---------------------------: | -------------------------: |
| Float         |            38.57% |             37.10% |                       — |                            — |                          — |
| PTQ           |            33.79% |             33.14% |             696 / 1,020 |                      5.09 pp |                          — |
| Fixed codes   |            35.30% |             34.97% |               690 / 864 |                      3.20 pp |                   −0.85 pp |
| Immediate QAT |            36.67% |             34.14% |               668 / 910 |                      4.04 pp |                    0.11 pp |
| Delayed QAT   |            36.43% |             34.78% |               645 / 835 |                      3.37 pp |                   −0.54 pp |

**No candidate qualified.** The best development and confirmation results came from different arms. Keep the float
checkpoint for this budget. Use a fresh independent split for another qualification.

On an RTX 4080 with JAX 0.11.2, teacher logits took 0.18–0.20 seconds and occupied 81,920 bytes per training arm. The
fixed-code and immediate QAT steps took 6.57 and 20.87 seconds to lower and compile. Delayed QAT required 9.43 seconds
for the warmup program and 22.24 for QAT. Median steady update times were 11.35, 17.44 and 17.99 ms for fixed, immediate
and the quantized portion of delayed training. These are synchronized eight-update scans after the first scan. JAX
allocator peaks were 121, 151 and 181 MB respectively. They include the teacher and baseline but exclude host memory.
These are single-run costs on a small training subset.

## Check a frozen retrieval index

Run the [retrieval example](../../examples/finetuning/quantized_retrieval.py) in the same environment.

```bash
.venv-recovery/bin/python examples/finetuning/quantized_retrieval.py
```

Look at the `rotated` control first. Negating all eight coordinates preserves every similarity between two rotated
vectors. On the example's 24 held-out single-token queries, each query's own token is its only relevant document. With a
rebuilt index it ranks first. With the original teacher index it ranks last. The two nDCG@10 scores are 1 and 0 even
though the pairwise error within the rotated queries is zero. This synthetic task checks the measurement procedure. It
cannot establish a useful training recipe.

The script starts from one BF16 student. It compares a BF16 base with row-wise INT8, packed row-wise INT4 and packed NF4
lookups on the same frozen NF4 projection. All arms train identically initialized rank-two BF16 LoRA factors with
Auxinax and cached teacher targets. It uses four-value companding groups and a one-value eligibility threshold so both
tiny adapter matrices actually have compressed moments. Keep the standard size threshold for larger models.

For the NF4 lookup, the script also runs supervised training alone and live teacher encoding. It checks that live and
cached supervision give matching held-out embeddings. The training batch has five valid queries including a repeated ID,
eight valid documents and one padded row per side. Every valid query must have a valid positive. The other seven
documents are negatives for that query.

Truncate to the deployment dimension, then L2-normalize in FP32. Keep matching teacher coordinates, pairwise query
similarities and similarities against **frozen teacher documents** as separate diagnostics. The example uses all three
errors as [experimental loss terms](../designs/03-core-qat-and-qlora.md#teacher-targets-for-recovery). Tune their
weights on independent validation queries.

The script times synchronized teacher calls and student steps separately. Charge cache construction once, including the
first compilation. Later calls may reuse compiled functions across modes. The padded FP32 cache uses `15 × 8 × 4 = 480`
bytes. At batch sizes `Q` and `D`, each dense FP32 query similarity matrix costs `4Q²` bytes and each cross-tower matrix
costs `4QD` bytes before gradients and compiler optimizations. Measure actual peak memory and cold compilation in fresh
processes. Cache only deterministic targets and invalidate them when the teacher, preprocessing, row order, mask or
dimension changes.

On the CPU control with JAX 0.11.2, the BF16 base occupied 1,432 bytes. The NF4 projection with INT8 rows occupied 904
bytes and either packed four-bit table brought this to 648 bytes. These counts include the frozen projection, its bias
and the table. They exclude optimizer state and workspace. All base models retrieved their own documents at rank one
before training. Four cached updates increased coordinate error in every arm. The INT4 lookup's frozen-index nDCG@10
fell to 0.985 while its rebuilt-index score stayed at 1. This small, deliberately easy task demonstrates the evaluation
controls.

On real data, evaluate against the deployed document vectors at every supported dimension. Use independent queries and
relevance judgments, including rare-token and language groups. Record the encoder and index identities. Report a rebuilt
index and its construction cost separately. See [recipe comparison](../designs/08-recipe-comparison.md).

### Multilingual text retrieval

The [EmbeddingGemma 2 benchmark](../../benchmarks/multilingual_retrieval.py) reads the verified text weights and
tokenizer from
[this model snapshot](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e) and
the five `test/{ara,deu,fra,hin,jpn}-eng.jsonl.gz` files from
[this Tatoeba snapshot](https://huggingface.co/datasets/mteb/tatoeba-bitext-mining/tree/4f65d2990c55534b6aa84eeb7da78b1f13c97426/test).
Cache them under the standard Hugging Face hub directory or pass `--hub PATH`. Use a fresh directory per run. The GPU
settings below reproduce the comparison on the same hardware and software stack.

```bash
uv pip install --python .venv-recovery/bin/python 'tokenizers>=0.22.2,<1' 'safetensors>=0.8.0'
for table in bf16 int8 int4
do
  XLA_FLAGS='--xla_gpu_autotune_level=0 --xla_gpu_exclude_nondeterministic_ops' \
    JAX_ENABLE_COMPILATION_CACHE=false \
    .venv-recovery/bin/python -m benchmarks.multilingual_retrieval \
      "retrieval-$table" --table "$table" > "retrieval-$table.jsonl"
done
```

This is a custom development experiment on public translation pairs. See
[Tatoeba bitext mining](https://aclanthology.org/Q19-1038/) and the [MTEB protocol](https://arxiv.org/abs/2210.07316)
for the original tasks. Read Arabic, German, French, Hindi and Japanese in that order. Skip repeated strings and token
sequences, identical translations and inputs longer than 64 tokens including the retrieval prompts. In each language,
take the first 64 usable pairs for training and the next 384 for scoring. Each of the 1,920 queries has one designated
positive in the combined English index. An alternative valid translation can therefore count as a miss. Break ties in
index order.

Use row-wise integer lookups and NF4 projections with 64 weights per scale. The BF16 control keeps both in BF16. The two
training arms start from the same reloaded checkpoint with the same rank-eight BF16 LoRA initialization on
`text_model.embedding_projection` and the same 20 batches of 16 pairs. Both use a contrastive loss with temperature
0.05, AdamW at 0.001 and four companded moment arrays totaling 21,760 bytes. The second arm adds the three teacher terms
from the small control. Reload each delta before scoring. The report includes the data, token and index hashes, nDCG@10,
Recall@10, per-language and rare-token scores, quantiles of per-query changes and the cost of each arm.
`paired_recall10` counts lost and gained hits. Its matched-pair score bounds and the query bootstrap in `paired_ndcg10`
use a one-sided 5% tail for each limit, conditional on this corpus. They are descriptive across these experiments.
Resampling queries does not capture uncertainty about a new index.

On an RTX 4080 with JAX 0.11.2, all three runs used exactly the same reference index at each dimension. The numbers
below use 768 coordinates. Rare queries contain a token occurring once in the evaluation query stream (1,517 queries).

| Base              | Frozen nDCG@10 | Rebuilt nDCG@10 | Rare, frozen | Top-10 hits lost / gained vs BF16 | Frozen after supervised / distilled |
| ----------------- | -------------: | --------------: | -----------: | --------------------------------: | ----------------------------------: |
| BF16              |        0.94011 |         0.94011 |      0.94398 |                             0 / 0 |                   0.94050 / 0.94050 |
| INT8 + NF4        |        0.93572 |         0.93755 |      0.93979 |                             8 / 4 |                   0.93591 / 0.93591 |
| Packed INT4 + NF4 |        0.92917 |         0.93166 |      0.93311 |                            13 / 3 |                   0.92934 / 0.92934 |

With the frozen index, Recall@10 before fine-tuning was 0.98281, 0.98073 and 0.97760 respectively. The estimated nDCG@10
drop against BF16 was 0.00439 for INT8 (limits 0.00180 to 0.00701) and 0.01094 for INT4 (0.00760 to 0.01431). Both INT4
recovery runs lost one additional hit. A small change in mean nDCG can hide the loss of a retrieval.

Look at the slices before choosing a lookup. INT4 reduced Arabic nDCG@10 from 0.8712 to 0.8472 at 768 dimensions. At 128
dimensions it lost 28 top-ten hits and gained seven across languages. This run gives no clear advantage to distillation
over supervised recovery. Use an independent evaluation for a deployment decision. See
[conversion and inference costs](../performance.md#multilingual-encoder-costs).

## Resume adapters with compressed optimizer state

The [sharded recovery test](../../tests/quantize/test_recovery.py) trains BF16 adapters on a frozen NF4 embedding and
projection. It uses two data replicas, then restores the same checkpoint on both the original mesh and a two-by-two data
and model mesh. Run it on four CPU devices from the environment above.

```bash
uv pip install --python .venv-recovery/bin/python pytest
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
  .venv-recovery/bin/python -m pytest -o addopts="" -q tests/quantize/test_recovery.py -k sharded
```

1. Save a Meristax delta. Hash its `adapter_config.json`, which records the tensor digests, and pass that hash as
   `model_checkpoint_id` when saving the complete Auxinax step state.
1. Load the delta against the verified base. Rebuild the same optimizer with the live
   `auxinax.integrations.lignax.LignaxQSpecCodec` and the original packing choice. The manifest alone cannot construct a
   custom codec. Initialize the restore template with the destination layout and check the delta digest and successful
   update count on load.
1. Keep complete 64-value groups on each model shard. A 128-wide row permits two of these shards. Splitting it four ways
   cuts through a group. Use `lignax.validate_sharding` before manually partitioning packed weights.
1. Compare the restored arrays exactly. Changing a matmul partition can change BF16 reduction order, so check the next
   step against the same state moved directly to the destination mesh without serialization.

A separate [fresh-process replay](../../benchmarks/retrieval_restart.py) pairs a packed INT4 lookup with a frozen NF4
projection, BF16 adapter and companded moments. From the Meristax checkout, run `python -m benchmarks.retrieval_restart`
with all three libraries installed. The first interpreter runs two updates on two CPU devices, saves the delta and
optimizer state, then moves the live arrays onto four devices. The second rebuilds a four-device template, verifies the
adapter identity and reloads. Both must produce identical state before the next step, and identical parameters, state,
loss and held-out queries after it. This includes the RNG streams and four sharded moment tensors. The check passed
within JAX 0.11.2 and within 0.12.1. It does not require the two versions to produce the same updates.

### Storage and replay control

An illustrative CPU run on JAX 0.11.2 compared the same two training updates and one resumed update for each moment
policy. The 32 × 128 factor qualifies for compression. The 3 × 32 factor stays in FP32 optimizer storage. Both moment
tensors, their scales, fallback arrays and scalar optimizer state are included in the optimizer column. The full step
state adds master weights, RNG streams and step bookkeeping. Byte counts describe logical arrays before replication.
Temporary bytes come from the compiled step's `memory_analysis().temp_size_in_bytes` on the two-by-two mesh.

| Moment policy       | Optimizer bytes | Step state bytes | Temporary bytes | Restore (ms) | Update cosine vs FP32 | Held-out MSE |
| ------------------- | --------------: | ---------------: | --------------: | -----------: | --------------------: | -----------: |
| FP32                |          33,566 |           50,408 |           4,800 |         5.61 |                     1 |     0.851246 |
| Companded eight-bit |           9,502 |           26,344 |          29,376 |         6.03 |               0.99934 |     0.851245 |
| Packed NF4          |           5,406 |           22,248 |          54,208 |         6.14 |               0.98148 |     0.851241 |

Restore time is the median of five synchronized optimizer reads after one warm-up, excluding template creation and delta
loading. The cosine uses the concatenated visible adapter changes on the third update. The loss compares predictions to
one-hot targets for six unseen token IDs, using the test's synthetic rule `id % 3`. Across all three policies, compiled
collective outputs totalled 16,772 bytes per device on the two-device mesh and 9,524 bytes on the four-device mesh,
counting tuple elements once. Actual interconnect traffic depends on the collective algorithm. Smaller stored moments
here increased temporary space. Measure peak device memory and task quality on your workload before choosing
compression.
