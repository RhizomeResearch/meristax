# LibreYOLO26 conversion and qualification

The [guide](../../how-to/detection.md) covers inference and training. The maintainer scripts compare against
[LibreYOLO26 at 47873d7](https://github.com/LibreYOLO/libreyolo26/tree/47873d71d1b95d3c06532a5bb1ac725984bb1e7c). Use
that checkout for `--source`, including `benchmarks`, `src` and `assets`. The conversion environment needs Meristax,
PyTorch, torchvision, timm, Pillow, OpenCV, pycocotools and PyYAML. These are isolated from the installed model code.
The reference run used CPU PyTorch 2.16.0, timm 1.0.32, NumPy 2.4.4 and JAX 0.11.2.

## Convert

Keep the source weights, converted weights and caches in an unsynced staging directory. The source manifest
[records the revision and SHA-256](../../../models/libreyolo26_sources.json) for each file. The converter verifies the
checkpoint before loading it with `weights_only=True`, checks class order and input resolution, accounts for all tensors
and verifies a strict reload. Use `--only libreyolo26_n` for one model. The classifier uses the checkpoint's HGNetV2
configuration. For other tasks the benchmark loader builds from `arch`. Quality rescoring reads the top-level evaluation
configuration.

```bash
work=$PWD/artifact-staging/libreyolo26
mkdir -p "$work/weights"
export HF_HUB_CACHE="$work/cache"
python - "$work/weights" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

sources = json.loads(Path("models/libreyolo26_sources.json").read_text())
for suffix, (revision, _) in sources.items():
    name = "LibreYOLO26" + suffix
    subprocess.run(["hf", "download", "LibreYOLO/" + name, name + ".pt",
                    "--revision", revision, "--local-dir", sys.argv[1]], check=True)
PY
python models/libreyolo26.py --source "$work/source" --weights "$work/weights" --output-dir "$work/converted"
```

## Compare

Use the COCO val2017 files `000000000139.jpg` and `000000000785.jpg` and the DOTA v1.0 validation images `P0003.png` and
`P0004.png`. The aerial inputs came from
[Last-Bullet/DOTAv1.0](https://huggingface.co/datasets/Last-Bullet/DOTAv1.0/tree/251502d4b016f95f2688471c32cd79d3764db058/DOTA_V1.0/val/images).
Each model sees two images. The operational check compares the host preprocessing against OpenCV or the official
classification transforms before forwarding both models. Replace `--staging "$work/converted"` with `--hub` to exercise
the pinned public factories with strict verification.

```bash
python models/qualify_libreyolo26.py --source "$work/source" --weights "$work/weights" \
  --staging "$work/converted" --images "$work/000000000139.jpg" "$work/000000000785.jpg" \
  --aerial "$work/P0003.png" "$work/P0004.png"
python models/qualify_libreyolo26.py --source "$work/source" --weights "$work/weights" \
  --staging "$work/converted" --raw-float64 --images "$work/000000000139.jpg" --aerial "$work/P0003.png"
```

The raw comparison promotes both networks and requires absolute error at most 1e-7 per element. The largest observed
difference across all 30 models on the COCO and DOTA inputs at their native resolutions was 5.29e-11. The six checked-in
nano fixtures use the same test on deterministic 64×64 inputs. Their commands are in the
[provenance manifest](../../../tests/data/reference_provenance.json).

In float32, convolution reduction order and folding BatchNorm affect dense activations. On upstream's `gug_base.jpg`,
the maximum absolute raw difference was 0.062012 and the largest per-output mean absolute difference was 0.000359. Each
checkpoint records the observed per-output errors alongside the upstream drift between unfused and fused execution.
Conversion rejects a mean or maximum above 1e-4 plus five times the corresponding fusion drift. The end-to-end checks
below use fixed absolute thresholds independent of fusion.

| Comparison across 60 evaluations            | Required | Observed                |
| ------------------------------------------- | -------- | ----------------------- |
| Retained classes in order                   | Exact    | 1,230 of 1,230          |
| Boxes in model pixels and angles in radians | 1e-3     | 5.50e-4                 |
| Scores                                      | 1e-5     | 4.42e-6                 |
| Pose joint coordinates and visibility       | 1e-3     | 6.11e-5                 |
| Original-resolution binary masks            | Exact    | Zero disagreeing pixels |
| Classification top five                     | Exact    | 10 of 10 images         |
| Classification probabilities                | 1e-5     | 1.08e-6                 |

An extra stress check on the non-aerial `gug_base.jpg` with the nano OBB checkpoint exceeded the FP32 box threshold at
0.00256 pixels. PyTorch's fused channels-last and unfused runs differed by 0.00351 pixels there. The maximum FP64
raw-head error across all 30 models on that image was 6.51e-11. The table covers the fixed COCO and DOTA images.

The two controls below isolate that stress case. With identical PyTorch FP32 heads, Meristax decoding and suppression
matched all six classes and scores with maximum box error 1.53e-5 pixels. With both networks promoted to FP64 before
decoding, the maximum box error was 3.06e-5. PyTorch alone moved by 0.00232 pixels between FP32 and FP64. These controls
use the same tolerances as the operational check. Running without `--obb-diagnostics` still reports the FP32 failure on
this input.

```bash
python models/qualify_libreyolo26.py --source "$work/source" --weights "$work/weights" \
  --hub --only libreyolo26_n_obb --aerial "$work/source/assets/source/img/gug_base.jpg" --obb-diagnostics
```

### GPU replay

Run the comparison commands with `--hub`, `JAX_PLATFORMS=cuda,cpu` and `JAX_DEFAULT_MATMUL_PRECISION=highest`. The GPU
run used an NVIDIA H100 80 GB, driver 615.71.10 and JAX 0.11.2 with CUDA 13. The upstream PyTorch network ran on CPU.
All 30 pinned checkpoints passed strict loading and the maximum FP64 raw-head error was 3.19e-11. The 60 FP32
evaluations kept the same 1,230 classes in order, binary masks and classification top five. Maximum absolute differences
were 4.89e-4 for boxes and angles, 5.07e-6 for scores, 9.16e-5 for pose and 7.31e-7 for classification probabilities.
The extra nano OBB stress image above also exceeded the box tolerance on GPU (0.00342 pixels, FP64 raw-head error
2.90e-12).

The [training example](../../../examples/training/libreyolo26.py) was also exercised on all six nano configurations with
pretrained weights and Xylax. At native resolution a head-only update on two synthetic examples changed head parameters
and running means, kept all parameters finite and advanced every BatchNorm counter once. Frozen parameters outside the
head stayed unchanged.

These checks cover conversion and inference on a small sample. They do not measure benchmark accuracy or establish
training trajectory parity. The native fine-tuning objectives use fixed loss weights, with no augmentation schedule,
late pose distillation or multi-epoch curriculum. Instance ROI supervision can be supplied separately or sampled from
the stride-4 masks. Semantic Dice is normalized over present image/class pairs.

## Measure

The comparison script reports per-model lowering and compilation wall time, median latency of three synchronized
single-image predictions after warmup and XLA temporary allocation bytes. Predictions include decoding and NMS where
applicable. Input preparation, host transfers after prediction and full-resolution mask materialization are separate.
Temporary bytes exclude parameter storage and do not estimate process peak memory. Disable the compilation cache when
measuring cold starts.

The following CPU measurements used ten logical cores on a Ryzen 9 7940HS with `JAX_ENABLE_COMPILATION_CACHE=false`.
Other checks shared the host. Timings are indicative, with no accelerator throughput claim.

| Nano task      | Compile (s) | Warm single image (ms) | XLA temporaries (MiB) |
| -------------- | ----------- | ---------------------- | --------------------- |
| Detection      | 1.68        | 79.2                   | 31.7                  |
| Objects365     | 1.14        | 68.9                   | 32.0                  |
| Segmentation   | 1.76        | 88.9                   | 32.5                  |
| Pose           | 1.52        | 61.4                   | 34.5                  |
| Oriented boxes | 2.48        | 207.5                  | 61.4                  |
| Classification | 0.57        | 17.6                   | 9.3                   |

### H100 inference

The same GPU ran a separate FP32 timing pass with `JAX_ENABLE_COMPILATION_CACHE=false`. Inputs were already on device.
Each run used COCO 139 or DOTA P0003 for oriented boxes, at the checkpoint's resolution. The batch of eight used
`jax.vmap(model.predict)` on copies of the same input. Compilation includes lowering. The warm measurements are medians
over 25 calls synchronized with `jax.block_until_ready` after five warmups. Throughput divides eight by the median batch
time in seconds. The temporary memory column comes from XLA's compiled memory analysis for one image.

| Factory                | Compile (s) | Single image (ms) | Temporaries (MiB) | Batch of 8 (ms) | Images/s at batch 8 |
| ---------------------- | ----------: | ----------------: | ----------------: | --------------: | ------------------: |
| `libreyolo26_n`        |        5.00 |              3.60 |              22.2 |            8.73 |                 916 |
| `libreyolo26_n_seg`    |        2.19 |              4.36 |              28.2 |           10.66 |                 750 |
| `libreyolo26_n_pose`   |        9.95 |              4.06 |              36.7 |           10.54 |                 759 |
| `libreyolo26_n_obb`    |        4.93 |             21.69 |              57.8 |           35.91 |                 223 |
| `libreyolo26_n_cls`    |        0.88 |              1.28 |               2.3 |            1.41 |                5693 |
| `libreyolo26_n_obj365` |        1.52 |              4.21 |              70.8 |           17.03 |                 470 |
| `libreyolo26_s`        |        3.33 |              5.66 |              42.3 |           16.94 |                 472 |
| `libreyolo26_m`        |        3.66 |              7.90 |              42.3 |           20.90 |                 383 |
| `libreyolo26_l`        |        8.02 |             12.26 |              78.2 |           40.47 |                 198 |
| `libreyolo26_xl`       |        7.27 |             15.91 |             106.3 |           62.58 |                 128 |

The single and batched runs agreed on the top five classes for classification, and on valid slots and retained class IDs
for the dense tasks. Image content and the number of retained candidates can affect timing.

## Publish

Follow the [publisher requirements](../environment.md). With an explicit publisher token in the configured environment
variable, `--cli` uses `hf upload` and checks the remote file set and digests before writing each pin. The CLI transport
refuses stale remote files. Review the dry run before an authorized publication.

```bash
python models/hub_publish.py --dry-run --cli --staging "$work/converted" --only libreyolo26_n
```
