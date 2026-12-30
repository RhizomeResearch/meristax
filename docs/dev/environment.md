# Development environment and hardware qualification

- **CUDA calibration and replay:** When selecting backends explicitly, set `JAX_PLATFORMS=cuda,cpu`. Collectors using
  `jax.debug.callback` still need a CPU backend on a GPU host. XLA can elide an FP16 or BF16 round trip under fusion.
  When the deployed rounding matters, use `core._quantize.preserve_narrow_cast` before widening and compare checkpointed
  values and gradients with the decoded tensor. For independent GPU fits, follow the
  [encoder replay settings](../research/performance.md#quantized-encoder-comparison). A fixed seed and highest precision
  alone do not stabilize XLA autotuning across processes.
- **Parallel tests (`pytest-xdist`):** `addopts` runs `-n auto --dist worksteal` (one worker per physical core, ~4 GB
  RAM each); cap with `-n <N>` or `PYTEST_XDIST_AUTO_NUM_WORKERS`, and debug in-process with `-n 0` (`--pdb` disables
  xdist itself; `-p no:xdist` errors on the `-n` in `addopts`). Keep tests order- and worker-independent: write under
  `tmp_path`, undo global changes through `monkeypatch`. CI shards are test directories and file patterns
  (`tests/ci_shards.py`), so new files need no shard edit.
- **Ruff import sorting:** Ruff sorts imports everywhere, including package `__init__.py` files, so a module must not
  rely on import order to dodge a cycle; move a shared name to a lower-level module instead (e.g.
  `meristax.training._typing`). `src = ["src", "tests"]` makes test helper packages (`cases`, `support`) first-party.
- **`jax` and `jax2onnx` coupling:** Do not work around `jax2onnx` bugs in Meristax; fix them upstream. Upgrade `jax` in
  `uv.lock` only alongside a compatible `jax2onnx` release and verify `tests/interop/test_onnx_export.py` and
  `tests/interop/test_onnx_quantized.py`. Keep `meristax.onnx` lazy (no eager `jax2onnx`/`onnx`/`onnx_ir`/`onnxruntime`
  or `lignax` imports on `import meristax.onnx`, and no `lignax` import for pure-float export or verification). The
  tested `jax2onnx` wheels install CPU `onnxruntime` transitively. Use a separate environment for `onnxruntime-gpu`. For
  ONNX Runtime CUDA parity with JAX CPU, pass `{"use_tf32": 0}` to the CUDA provider. Disabling graph optimization
  leaves TF32 enabled. Check [provider dispatch](../how-to/export.md) separately at serving precision. Call
  `jax.effects_barrier()` before reading host state filled by unordered `jax.debug.callback(..., ordered=False)` loops.
  Test a sibling exporter with its declared dependencies in a separate environment. A `PYTHONPATH` override of
  `jax2onnx` 0.20 over `onnx-ir` 1.1 loses Loop metadata. The draft requires `onnx-ir>=1.2.0`.
- **GPU runs & numerical tolerances:** `uv.lock` installs CPU `jaxlib`; overlay CUDA wheels without mutating the lock
  via
  `devenv shell -- bash -c 'export LD_LIBRARY_PATH=/run/opengl-driver/lib:$LD_LIBRARY_PATH; uv run --with "jax[cuda12]==0.11.2" pytest ...'`,
  and set `JAX_DEFAULT_MATMUL_PRECISION=highest` on GPU when checking `float32` parity (avoiding TF32). On CPU, never
  assert bit-identity between eager and `jit`/`vmap` outputs (XLA transpose and FMA rewrites vary across CPU families).
- **EmbeddingGemma 2 GPU gradients:** Keep the stem output mask as one `mask[::4]` slice. Chaining two `[::2]` slices
  can abort XLA Triton GEMM compilation on CUDA during the backward pass. Exercise
  `tests/multimodal/test_embeddinggemma2.py::test_checkpoint_remat_and_frame_chunking_gradients` on GPU.
- **Accelerator checkpoints:** Even `jax.device_put(array, cpu)` can retain an unpacked host copy on the original device
  array. Use `_host_array` for one-leaf transfers and check host memory growth across repeated layers.
- **Physical multi-GPU BatchNorm parity:**
  `tests/vision/test_pmt.py::test_reference_batchnorm_synchronizes_across_devices` forces two CPU devices. To check the
  same outputs, gradients and running state on hardware, run
  `CUDA_VISIBLE_DEVICES=0,1 python tests/cases/pmt_batchnorm_distributed.py` in the CUDA-enabled environment.
- **Distribution tests (`tests/test_distribution.py`):** Compares any existing `dist/` archives against current source
  and `pyproject.toml` version; rebuild with `uv build --clear --no-sources` (or into a staging dir) when stale archives
  fail.
- **Pretrained weights & publishing:** `src/meristax/_hub_manifest.json` pins every published checkpoint (repository,
  subfolder, 40-character commit, per-file SHA-256); `pretrained=True` accepts exactly the variants it lists, and
  `models/hub_publish.py` is its only writer. Publish staged `save_model` directories (one per variant under
  `--staging`) with
  `MERISTAX_PUBLISH_HF_TOKEN=... devenv shell -- uv run python models/hub_publish.py --staging <dir> --expected-user <hf-user> [--only <repo-or-variant> ...]`
  (`--dry-run` renders every card offline); it never reads ambient Hugging Face credentials, skips repositories whose
  files already match the manifest, and rewrites the manifest atomically. Repositories, licenses and cards are data in
  `models/huggingface/repositories.toml`; conversion scripts share `models/_conversion.py` and write to
  `artifact-staging/converted` by default. For a README refresh, use `--cards-only --only <variants...>` with the
  identical staged files. This checks the pinned digests, commits only the model card against the pinned parent,
  verifies every remote file at the resulting revision and advances its manifest entry. Run `--dry-run` first. The
  default transport removes unstaged files from a selected repository. The optional `--cli` transport refuses stale
  files and verifies remote digests after `hf upload`. Include both `tokenizer.json` and the original
  `sentencepiece.model` beside `tips_vitb14_hr_text/config.json` to retain both formats on the Hub. Tests that need
  manifest entries patch them with `tests/support/hub.py:use_manifest`; only the coverage tests listed in
  `docs/dev/testing.md` read the shipped manifest. `MERISTAX_VERIFY=auto|fast|strict` sets how cached Hub files are
  re-hashed on load. Multi-GB uploads need `TMPDIR` and `HF_XET_CACHE` on a writable disk path (`/tmp` is RAM-backed).
  The Hub allows 100 collection creations a day, and creating one that exists still counts, so `--collections` stops
  instead of sleeping on a long rate limit; rerun it without `--staging` once the limit resets.
- **`models/` imports:** scripts there put the repository root at `sys.path[0]` (never `models/`, where `models/ast.py`
  shadows the standard library) before any import that reaches `ast` (`dataclasses`, `inspect`, `unittest.mock`), and
  import shared code as `models._conversion`; pytest already puts the root on `sys.path`.
- **Markdown licenses, `artifact-staging/`, and large fixtures:** Escape numbered legal clauses as `4\.` in Markdown
  licenses so `mdformat --wrap 120` does not renumber them to `1.`. `artifact-staging/` is Syncthing-ignored but **not**
  git- or pytest-ignored—clean scratch files there (or add a local `.gitignore` / `conftest.py` `collect_ignore_glob`)
  before finishing. Track new >1 MiB fixtures once with `jj --config snapshot.max-new-file-size=2MiB status`.
