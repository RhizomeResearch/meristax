# Reproduce benchmark measurements

These commands use the environments and inputs of the linked studies. Prepare checkpoints, caches, scratch space and
accelerator access before reproducing a measurement.

## [MobileNet recovery arms](../../research/quantized-recovery.md)

```bash
export XLA_FLAGS='--xla_gpu_autotune_level=0 --xla_gpu_exclude_nondeterministic_ops'
export JAX_ENABLE_COMPILATION_CACHE=false
for arm in ptq fixed immediate delayed
do
  python -m benchmarks.mobile_recovery "$OUTPUT/float/checkpoint" "$RECOVERY" "$arm" --hub "$HUB" || exit 1
done
```

## [MobileNet confirmation](../../research/quantized-recovery.md)

```bash
python -m benchmarks.mobile_recovery "$OUTPUT/float/checkpoint" "$RECOVERY" confirm --hub "$HUB"
```

## [Multilingual text retrieval](../../research/quantized-recovery.md)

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

## [Paired CPU benchmark](../../research/performance.md)

Capture the baseline before editing.

```bash
mkdir -p .cache/performance-baseline
cp -R src/meristax .cache/performance-baseline/
```

After applying the change, compare both versions.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run benchmarks/performance.py \
  --baseline-source .cache/performance-baseline \
  --output .cache/performance-results.json
```

## [Quantized encoder comparison](../../research/performance.md)

```bash
XLA_FLAGS='--xla_gpu_autotune_level=0 --xla_gpu_exclude_nondeterministic_ops' \
  JAX_ENABLE_COMPILATION_CACHE=false \
  python benchmarks/ptq_comparison.py --output /path/to/new-results --rank --restore
python benchmarks/paired_quality.py --trials 10000 --scipy
```

## [Training throughput](../../research/performance.md)

```bash
PYTHONPATH=src XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest \
  python benchmarks/training.py --model vision --mode lora --dtype bfloat16 --devices 8 --batch 64 --steps 60
```

## [AdamW training](../../research/adamw-performance.md)

```bash
export JAX_PLATFORMS=cuda,cpu JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.90

CUDA_VISIBLE_DEVICES=0 python benchmarks/adamw_training.py --data "$data" \
    --mode full --dtype float32 --seed 44 --batch 64 --steps 300 --write-base fashion-base
CUDA_VISIBLE_DEVICES=0 python benchmarks/adamw_training.py --data "$data" --base fashion-base \
    --mode lora --dtype float16 --seed 1 --steps 1500 --evaluate --gradient-check
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python benchmarks/adamw_training.py --data "$data" --base fashion-base \
    --mode full --devices 8 --batch 256 --steps 350 --checkpoint --prefetch
```

## [Parity evidence and resource check](../../concepts/audio-preprocessing.md)

```bash
uv sync --locked --group dev --group reference
uv run --group reference python models/audio_preprocessing.py \
  --output-dir ../artifact-staging/meristax-audio-references
uv run python models/validate_references.py
```

## [Measuring packed token tables](../../how-to/checkpoints.md)

```sh
XLA_PYTHON_CLIENT_PREALLOCATE=false python benchmarks/packed_lookup.py --directory ../artifact-staging
```
