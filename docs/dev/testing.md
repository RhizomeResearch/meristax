# Testing strategy

Meristax treats numerical values, shapes, dtypes, PyTree structure, public import paths, and checkpoint compatibility as
API contracts. The suite is organized around shared inventories under `tests/cases/`; completeness tests compare those
inventories with the live model and layer registries so a newly registered family cannot silently miss cross-cutting
coverage.

## Layout

`tests/` mirrors the package. Each subpackage has a directory (`core/`, `vision/`, `audio/`, `language/`, `multimodal/`,
`tabular/`, `timeseries/`, `conversion/`, `training/`, `quantize/`) holding one `test_<module>.py` file per source
module, and tests of top-level modules (serialization, catalog, registry, utilities, pretrained metadata, documentation
snippets, distribution, package metadata, upstream reference parity) sit directly in `tests/`. Cross-cutting export
checks over every model family (ONNX export, PRNG-free inference) live in `interop/`. Shared helpers are imported from
`support/` (`support.optional`, `support.pathlike`, `support.jaxpr`, `support.random_models`), the model, layer, and
training inventories from `cases/`, and checked-in fixtures are read from `data/`. Every test directory is a package,
and training fixtures import as `training.fixtures`.

Tests that need some values, but not those of an initializer, take them from `support.random_models`: `normal` draws
inputs, and `random_module` and `random_model_case` fill a module or a tiny production model. They use NumPy, while each
initializer and each new shape of `jax.random.normal` compiles a program of its own, in every worker.

## Testing the guides

The `docs:training` job uses the locked dev environment plus `multimodal` and `extras`. The lock resolves Lignax from
PyPI. By default the job installs the released Auxinax package. On branch pipelines, set `AUXINAX_REF` to a reviewed
GitLab commit to test a candidate. A full 40-character commit SHA also pins Auxinax for starter qualification. Tags
always use the published package.

```bash
uv sync --locked --group dev --extra multimodal --extra extras
uv pip install --python .venv/bin/python "auxinax>=3,<4" "optax>=0.2.8,<0.3"
MERISTAX_DOCS_STRICT=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -n 2 -q tests/test_docs_snippets.py tests/test_docs_links.py tests/test_examples.py
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 .venv/bin/python -m pytest -o addopts="" -q tests/quantize/test_recovery.py -k sharded
```

## Test tiers

- The ordinary offline suite covers every registered model family with a tiny production model, deterministic reference
  output, feature contract, PRNG-free inference check, ONNX Runtime parity, and a bfloat16 run within 5% relative L2
  error of its float32 output. Representative input-contract groups additionally cover JIT, `vmap`, and gradients.
- Layer registry tests cover every alias, while focused layer modules retain the mathematical and validation tests that
  are specific to their implementation.
- Fine-tuning tests retain small synthetic unit fixtures and add production-model integration across every stable
  `TrainableMode`, every `PEFTConfig` family, and vision, convolutional, audio, language, tabular, and time-series
  models.
- [Documentation examples](../../tests/test_docs_snippets.py) run in page order with an isolated namespace and a
  temporary directory per guide. `docs-test:requires=auxinax,optax` identifies optional imports. CI sets
  `MERISTAX_DOCS_STRICT=1` so missing extras fail. The [scripts](../../tests/test_examples.py) use the same offline
  guard. Use `MERISTAX_DOCS_NETWORK=1` separately to run the supplementary checks under `docs/dev/qualification/`
  against live checkpoints and data in their guide's namespace. Select one relevant guide with pytest `-k` and check its
  requirements before incurring download costs. Accelerator procedures and publication fragments are excluded from that
  opt-in run.
- Upstream numerical parity is marked `reference_parity`. It uses committed fixtures and tolerances from
  `tests/data/reference_provenance.json`. The tests never download: `models/prefetch_reference_checkpoints.py` fills the
  Hugging Face cache with the published checkpoints at the commits and SHA-256 digests the release pins, and a test
  whose checkpoint is not cached skips (or fails with `MERISTAX_REQUIRE_REFERENCE_CACHE=1`) through
  `tests/support/reference_cache.py:require_cached_variant`. The six LibreYOLO26 fixtures compare raw nano outputs.
  Follow [LibreYOLO26 qualification](qualification/libreyolo26.md) for all sizes and end-to-end predictions.
- Hub tests without network: `tests/support/hub.py` provides `install_fake_hub`, an in-memory Hub whose
  `hf_hub_download`, `model_info`, `create_repo`, `list_repo_files` and `create_commit` serve and update a fake
  repository, and `use_manifest`, which patches the release manifest. `tests/test_hub_manifest.py` checks the shipped
  manifest schema and `models/hub_publish.py` offline. The minimum-dependency CI job installs `safetensors` only as a
  test oracle for Meristax's own reader and writer.
- Manifest coverage: a few tests read the shipped `src/meristax/_hub_manifest.json` and pass only once it publishes
  every variant `models/huggingface/repositories.toml` lists: `tests/test_pretrained_coverage.py`,
  `tests/test_hub_manifest.py::test_manifest_pins_every_variant_in_its_published_repository`,
  `tests/test_model_variant_inventory.py::test_every_published_checkpoint_maps_to_a_named_factory`, and
  `tests/test_reference_parity.py::test_reference_fixtures_name_published_variants`. Every other test patches the
  entries it needs with `use_manifest`.

The ordinary suite deselects both reference-parity markers and merge-request jobs remain offline. Heavy upstream parity
runs on scheduled pipelines and may be started manually from the GitLab UI; it is not a publish prerequisite. An
explicit command-line `-m` selection overrides the default deselection.

## Commands

Run focused and full checks with the contributor-standard `uv` environment:

```bash
uv run pytest tests/path/to/test_file.py -q
uv run python tests/ci_shards.py validate
uv run pytest
```

The suite runs in parallel through pytest-xdist: `addopts` passes `-n auto --dist worksteal`, which starts one worker
per physical core. Each worker is a multithreaded JAX process that peaks at about 4 GB, so cap the count on smaller
machines with `-n 4` or `PYTEST_XDIST_AUTO_NUM_WORKERS=4`. Pass `-n 0` to run in-process when debugging with `print` or
breakpoints; `--pdb` disables xdist by itself. `-p no:xdist` fails, because `addopts` still passes `-n`. Tests must stay
safe to run in any order on any worker: write only under `tmp_path`, scope `chdir` and environment changes with
`monkeypatch`, and leave global registries and JAX configuration unchanged.

CI splits the suite into four shards, each run with the same xdist options through
`uv run python tests/ci_shards.py <shard>`: `training` (`tests/training`), `sam3` (`tests/vision/test_sam3*.py`),
`vision` (the rest of `tests/vision`), and `other` (every remaining test). The shards are directories and file patterns,
so a new test file joins one without an edit, and `validate` checks that together they collect each test exactly once.

The Python 3.12 minimum-dependency job runs the same four shards in separate GitLab jobs. Each checks the lowest direct
versions before running its tests with `.venv-minimum/bin/python`. The two ONNX interop modules run in the regular
matrix with the export dependencies installed.

Run strict parity against the saved upstream outputs with the runtime extras. The separate
[reference environment](../../tests/data/README.md#environment) is for generating fixtures. Its Transformers dependency
requires Tokenizers 0.23, while Meristax text preprocessing uses Tokenizers 1.x.

```bash
uv sync --locked --group dev --extra multimodal
uv run --no-sync python models/prefetch_reference_checkpoints.py
MERISTAX_REQUIRE_REFERENCE_CACHE=1 uv run --no-sync pytest -m reference_parity \
  tests/test_reference_parity.py tests/vision/test_sam3_reference.py tests/audio/test_preprocessing_parity.py
```

### Xylax preprocessing

The required `test:preprocessing` job runs on Python 3.12 with JAX 0.11.2 and 0.12.1. On a branch, set `XYLAX_REF` to a
reviewed GitLab commit to exercise an unpublished Xylax candidate. A release tag always tests the published package. The
test fetches only the two AST checkpoints and then runs offline with missing checkpoints treated as errors.

```bash
uv venv .venv-preprocessing --python 3.12
python=.venv-preprocessing/bin/python
uv pip install --python "$python" --no-sources -e . "xylax[vision,acoustic]>=2.1,<3" \
  "jax==0.11.2" "jaxlib==0.11.2" pytest safetensors
"$python" models/prefetch_reference_checkpoints.py --skip-video \
  ast_base_patch16_audioset_10_10_0_4593 ast_base_patch16_speechcommands_v2_10_10_0_9812
HF_HUB_OFFLINE=1 MERISTAX_REQUIRE_REFERENCE_CACHE=1 "$python" -m pytest -o addopts="" -q \
  tests/test_xylax_preprocessing.py tests/audio/test_preprocessing_parity.py
HF_HUB_OFFLINE=1 MERISTAX_REQUIRE_REFERENCE_CACHE=1 \
  XLA_FLAGS="--xla_backend_optimization_level=0 --xla_llvm_disable_expensive_passes=true" \
  "$python" -m pytest -o addopts="" -q -m reference_parity tests/test_xylax_preprocessing.py
```

The tests cover all six LibreYOLO26 input recipes, AST filterbanks, encoder tokens and logits, and packed records. The
second invocation repeats encoder parity with Xylax's CPU test flags. The wheel pair also passed the 19 preprocessing
checks and three image scaling tests on an H100 with both JAX versions. Use
`JAX_PLATFORMS=cuda,cpu JAX_DEFAULT_MATMUL_PRECISION=highest` for the GPU run and start one environment at a time.

Choose the boundary by what the loader must reproduce.

| Input                                      | Ownership                                                                                                                                               |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Fixed RGB images and dense labels          | Serialize `rgb-v1`. Xylax transforms the image and annotations together and returns the inverse geometry.                                               |
| AST waveforms                              | Serialize `ast-v1` for the pinned checkpoint. Use Xylax's named presets for training recipes that also center the entire waveform.                      |
| NaFlex patches and EmbeddingGemma2 records | Use `xylax.sources.wrap(..., adapter=...)` for records. Keep patch budgets, positions, placeholder expansion and collation with the Meristax processor. |

### SAM 3.1

SAM 3.1 full-weight parity, video included, runs in the scheduled job on CPU: the component case in
`tests/test_reference_parity.py` and all of `tests/vision/test_sam3_reference.py`. On a GPU, set
`JAX_DEFAULT_MATMUL_PRECISION=highest`. Its fixtures come from the reference run in its own environment, because the
reference needs NumPy below 2 and a CUDA GPU; `tests/data/README.md` has the setup and commands. The video check reads a
fixture in the `RhizomeResearch/meristax-test-fixtures` dataset, pinned by commit and digest in
`tests/cases/sam31_video_fixture.py`, because its 48 frames do not belong in the repository, and the prefetch script
downloads it for the scheduled job. Its bfloat16 check requires float32's decisions and bounds each frame's median
object rather than its worst one, a tradeoff recorded in `docs/designs/01-sam3.md`.

The direct T0-vs-upstream API check is intentionally manual because the gated upstream snapshot is not redistributable.
Set `T0_ALPHA_CHECKPOINT`, cache the published `t0_alpha` checkpoint with
`uv run python models/prefetch_reference_checkpoints.py`, and run
`uv run pytest -m live_reference_parity tests/timeseries/test_t0.py`. The other live checks
(`tests/vision/test_models.py`, `tests/vision/test_pmt_reference.py`) read the prefetched cache the same way.

Low-precision hardware compute qualification lives in `tests/quantize/test_compute.py` (offline CPU + 4-device emulated
GSPMD/`shard_map` parity under `XLA_FLAGS=--xla_force_host_platform_device_count=4`) and
`tests/quantize/test_compute_gpu.py` (automatically skipped without CUDA; qualifies Ada, Hopper, and Blackwell native
parity, 1-row FP8 barriers, `compiled.memory_analysis()` coalesced `wgrad` and QDoRA rematerialization, and
`AxisType.Explicit` `scaled_matmul`). Standalone hardware benchmarks live in `benchmarks/low_precision_compute.py`
(`--gate {fp8_amax,fp8_delayed,conv1x1}`).

For a selected local ViT probe, the offline qualification runner checks admitted upstream reference tensors and attempts
ONNX Runtime parity for pooled and spatial feature/head graphs. Supply a digest-bound reference directory containing
`checkpoint-record.json`, `qualification-report.json`, `numerical-results.json`, and its named NPZ fixtures:

```bash
JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python models/qualify_vit_probes.py \
  --checkpoint /path/to/verified-checkpoint-directory \
  --reference-dir /path/to/reference-package \
  --output /path/to/qualification-report.json \
  --portable-output /path/to/portable-qualification-report.json
```

The runner enforces a 1 GiB checkpoint profile with explicit tensor and metadata limits. The report records exact source
and checkpoint digests, per-case numerical results, and separate export results. A failed export retains the exception
and can be reproduced for one graph with `--export-only --head pooled` or `--export-only --head spatial`, using the same
checkpoint and reference arguments. The selected offline result is retained in
`tests/data/vit_probe_qualification.json`. An exporter result is not inferred from native JAX inference.

Regenerate the small Meristax-only model-family regression file after an intended numerical change, then review its
diff:

```bash
uv run python models/generate_model_contract_references.py \
  --source-revision <reviewed-revision> --force
```

The snapshot covers only each case's `FeatureSpec` path (the `features` endpoint for spatial cases, the backbone for
EoMT, PMT and SAM 3, the encoder for T0); heads, decoders and final norms outside that path are not covered by it. The
cases in `tests/cases/model_cases.py` must stay sensitive to their weights. GroupNorm models need several channels per
group (`norm_max_group` or a width of at least 64), and SHViT needs a width of at least 16 so its `dim // 8` stem has
more than one channel. Branches that start at zero, at a 1e-6 LayerScale, or behind a `trunc_normal(0.02)` projection
need `support.init_signal.with_signal`; on such small-init leaves its noise outweighs the draw, so their init scale is
covered by `tests/vision/test_weight_init.py` and `tests/vision/test_models.py`, not by the snapshot.
`tests/test_reference_data.py::test_model_output_reference_moves_with_each_early_block_operator` enforces this: add one
leaf per early-block operator to its `_OPERATOR_WEIGHTS` when adding a case.

Statistical init checks use `tests/support/init_stats.py` (`assert_uniform`, `assert_normal`, `assert_lecun_normal`; six
standard errors, plus a lower bound on the share of draws beyond two standard deviations that tells a normal from a
uniform or truncated draw) rather than per-file bounds.

Upstream reference fixtures must still be generated by their pinned upstream implementations into a temporary directory
and reviewed with `models/validate_references.py`; Meristax outputs must never be used to fabricate upstream parity
data.

## Verifying low-precision changes

Keep the first successful path short for an engineer and the settings and evidence inspectable for a researcher. Start
with a current floating reference. Test one independently derived numerical invariant per distinct failure mode,
including support boundaries and negative cases. Extend parameterized fixtures before adding another end-to-end run.
Remove duplicate implementation snapshots and fixtures that cannot fail independently. Keep costly convergence, hardware
and corpus experiments in benchmarks. The [comparison design](../designs/08-recipe-comparison.md) identifies suitable
independent references and the [performance guide](../research/performance.md#quantized-encoder-comparison) records a
measured workload.

For changes crossing package boundaries, build all three wheels from their source distributions with
`uv build --no-sources` in each checkout. Install those wheels together in a fresh environment with JAX 0.11.2. Verify
imports, the [offline student example](../research/quantized-recovery.md), checkpoint reload and at least one failure
that crosses the changed boundary. Exercise both supported meshes and invalid partitions for distributed changes. Label
host-emulated device tests separately from physical GPU data. Capture cold compile, warm latency, throughput, compiler
buffers and synchronized device peaks before and after performance changes. Remove unused branches, duplicate math and
specializations that do not pay for their complexity. Keep the affected directory contracts, designs, tutorials and
runnable examples aligned.

### Isolated sibling builds

The Meristax wheel requires `lignax>=0.3.0,<0.4.0`. The distribution test installs the wheel outside the checkout, so an
editable sibling alone cannot satisfy it.

To test local builds, place the three matching checkouts side by side. Record their revisions, then run these commands
from Meristax using an empty directory outside the checkouts.

```bash
mkdir -p ../artifact-staging
wheels=$(mktemp -d "$PWD/../artifact-staging/wheels-XXXXXXXX")
for package in ../lignax ../auxinax .; do
    uv build --no-sources --out-dir "$wheels" "$package"
done
uv venv "$wheels/clean" --python 3.12
uv pip install --python "$wheels/clean/bin/python" "$wheels"/*.whl "jax==0.11.2" "jaxlib==0.11.2"
uv pip check --python "$wheels/clean/bin/python"
"$wheels/clean/bin/python" -I examples/training/quantized_recovery.py
```

For the [distribution tests](../../tests/test_distribution.py), start with an empty `dist/` and the development
environment. Supply the candidate wheels to the nested installer. A missing `dist/` skips these tests.

```bash
uv build --no-sources
UV_FIND_LINKS="$wheels" uv run --locked python -m pytest -n 0 tests/test_distribution.py
```

Keep ONNX runtime checks separate because the new W4 layout needs a compatible [exporter](../how-to/export.md).

### Release order

Release Xylax 2.1 before tagging Meristax 3.1 so the required preprocessing job can install the public wheel. The core
Meristax package remains usable without Xylax. Verify a standalone build with the locked Lignax package.

```bash
unset UV_FIND_LINKS
uv lock --check
uv sync --locked --python 3.12 --group dev
uv build --no-sources
uv run --locked python -m pytest -n 0 tests/test_distribution.py
env -u UV_PROJECT_ENVIRONMENT python tests/doctor/verify_release.py
```

## Explicit reference gaps

Trusted upstream fixtures are not yet committed for the EUPE ConvNeXt converter or the TIPS vision and text converters.
Their pretrained identifiers and conversion paths remain mandatory inventory entries, so adding a fixture updates an
explicit gap instead of relying on an unnoticed skip.

ONNX adapters are batched through `vmap`. The model inventory can mark a family unbatched (`onnx_batched=False` with an
`onnx_batch_limitation` reason) so such an exception cannot become an unnoticed fallback; no family needs it. The
exports of MLLA, batched PartialFormer, SAM 3.1 and the `RoPE` and Swin position-embedding tables need jax2onnx 0.19.0
or newer, which the `dev` group requires; earlier releases fail inside jax2onnx (enpasos/jax2onnx#291).
[ONNX interop tests](../../tests/interop/test_onnx_export.py) use strict expected failures for jax2onnx 0.19.0 on five
`jax.image.resize` cases and five symbolic batch cases. PyPI 0.20.0 passes the resize cases but still fails the five
symbolic batches. The local draft shares the version number and passes both sets. Verify
[export capabilities](../how-to/export.md#export-and-verify-quantized-models) in a clean environment before interpreting
the results.

## Maintaining the API reference

The API reference is deterministic checked-in Markdown generated directly from the live objects in
`meristax.training.__all__`; no site generator or theme stack is required. After changing the public training API,
regenerate it from the repository root:

```bash
uv run python docs/reference/generate_api_reference.py
```

Use `--check` to verify export coverage, generated signatures and defaults, local links and anchors, and that the
checked-in pages are current.
