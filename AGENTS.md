# AGENTS.md

Repository-specific reference for `Meristax` (`meristax`, Python 3.12–3.14 multimodal models in JAX and Equinox).

## Blueprints, Specs, And Docs

- **Codebase map & invariants:** Read [src/meristax/EGM.md](src/meristax/EGM.md) for package topology (`core`, `vision`,
  `language`, `audio`, `multimodal`, `tabular`, `timeseries`, `training`, `quantize`, `onnx`, `conversion`), global
  invariants, and links (directly or through each package's contract) to the per-directory `EGM.md` contracts. Read the
  target directory's `EGM.md` (including its `## Verification` command) before modifying code in it. Note that `models/`
  holds maintainer conversion and reference-generation scripts, not the installed package.
- **Design specs & references:** Authoritative specs live under [docs/designs/SITEMAP.md](docs/designs/SITEMAP.md).
  Mutate existing `docs/designs/0X-*.md` specs in place when behavior evolves—changes to `docs/designs/` require prior
  approval. See [docs/dev/testing.md](docs/dev/testing.md) and [tests/data/README.md](tests/data/README.md) for test
  tiers and upstream parity fixtures, and [docs/research/performance.md](docs/research/performance.md) for softmax and
  cuDNN attention design.
- **Post-change sync:** After checks pass, update every affected per-directory `EGM.md` in its existing style (no prior
  approval needed). When behavior or an approved design changes, check [public guides](docs/index.md),
  [examples](examples/README.md), [packaged skill](src/meristax/.agents/skills/meristax/SKILL.md) and README in the same
  revision. Update the affected ones, regenerate the training reference when its public API changes and report material
  decisions to leave them unchanged. For shared contracts verify the starter and notify the docs maintainer of affected
  journeys and orchestration guidance. Edit skill sources here. Distribution copies are generated.
- **Scratch & intake:** Write ephemeral EGM scratch (briefs, plans, checklists, reports) to git-ignored `tmp/egm/`. Raw
  team intake lives in git-ignored `tmp/intake/`; extract durable constraints into `docs/designs/` only when asked, and
  never link `tmp/intake/` from tracked files.

For a code or approved design change with no documentation impact, explain it in the merge request with a
`Documentation impact: <reason>` line. The release checker also accepts corresponding EGM, example, guide or skill
edits.

## Cross-Cutting Code Conventions

- Use `meristax.training as mxt` for fresh and pretrained models and `auxinax.training as axt` for optimizer
  integration. Keep PEFT delta APIs such as `FineTuneBundle` distinct from generic `TrainingPlan` construction. When
  changing a shared plan contract, exercise both the [scratch example](docs/tutorials/train-from-scratch.md) and
  [LoRA workflow](docs/tutorials/lora.md).

- **API & checkpoint stability:** Numerical values, shapes, dtypes, Equinox PyTree leaf structure, public import paths,
  and checkpoint signatures (`meristax.serialization.load_weights`) are public API. Keep optional extras lazy with an
  actionable `ImportError` naming the extra, and do not add compatibility aliases for renamed parameters unless asked.

- **Unbatched modules & PRNG-free inference:** Models and layers process one unbatched example (`jax.vmap` batches; see
  [src/meristax/EGM.md](src/meristax/EGM.md) for `T0` and modality exceptions). Forward and feature endpoints take
  `key: PRNGKeyArray | None = None` (fine-tuning wrappers pass `key=None` explicitly, overriding non-`None` defaults)
  and split keys with `meristax.core._prng.split_for_mode` so `key=None` works under static `inference=True`
  ([src/meristax/core/EGM.md](src/meristax/core/EGM.md)).

- **Parameters, buffers, and static tables:** Optimizers update every trainable array leaf (weight decay moves leaves
  even through `stop_gradient`). Compute static-config tables (RoPE frequencies, coordinate grids) via properties
  instead of storing them; declare non-trained stored arrays with `meristax.core.parameters.buffer()` and read them
  through `jax.lax.stop_gradient`. Modules that compute static tables declare `_has_computed_tables = True` so
  model-identity hashes include their settings (`meristax.core.paths.computed_value_settings`). Checkpoints name tensors
  by PyTree path, so renaming or reshaping a leaf breaks every published checkpoint of that model: re-convert and
  republish it ([src/meristax/EGM.md](src/meristax/EGM.md)).

- **Low-precision (`bfloat16`) numerics:** Compute numerically sensitive ops (attention logits, softmax, norms, scan
  exponents, pooling accumulators) in at least `float32` and cast back to the input dtype; for a matmul such as
  attention logits, pass `preferred_element_type=jnp.float32` so a bfloat16 product is accumulated in float32, not
  rounded and then cast. For normalized features, test gradients at an exactly zero vector as well as finite forward
  values. Pass masks to softmax via `where` (not `-inf` fills) so fully masked rows return zeros; token attention uses
  `jax.nn.softmax`, while other softmaxes and classification losses use `meristax.core.ops`
  ([src/meristax/core/ops/EGM.md](src/meristax/core/ops/EGM.md)). Switch opt-in cuDNN attention via
  `meristax.core.layers.with_attention_implementation`
  ([src/meristax/core/layers/EGM.md](src/meristax/core/layers/EGM.md)).

### Dimension Naming

Match constructor parameter names to the operation domain (never mix input `dim` with `out_channels` in one
constructor):

- Linear layers and heads: `features`, `in_features`, `out_features`.
- Width-preserving token/embedding modules: `dim`; width-changing: `in_dim`, `out_dim`.
- Image/audio-to-token projections: `embed_dim` for token output width.
- Channel-preserving convolutions: `channels`; channel-changing: `in_channels`, `out_channels`.
- Mixed-domain modules: name both sides explicitly (e.g. `in_channels` to `embed_dim`).

## Commands And Tooling Pitfalls

Anything importing `jax` must run inside `devenv shell` (outside it, `jaxlib` misses `libstdc++.so.6`):

```bash
devenv shell -- uv run pytest tests/path/to/test_file.py::test_name -n 0 -q        # focused test, in-process
devenv shell -- uv run ruff check src tests examples models                        # lint
devenv shell -- uv run ruff format --check src tests examples models               # Python format check
devenv shell -- uv run mdformat --check --wrap 120 ./*.md LICENSES docs examples models src tests
devenv shell -- uv run ty check src                                                # type check
devenv shell -- uv run python tests/ci_shards.py validate                          # CI test-shard coverage
devenv shell -- uv run python docs/reference/generate_api_reference.py --check     # training API docs sync
devenv shell -- uv run pytest -q                                                   # offline suite, parallel
```

- **Devenv venv & lockfile:** If `devenv shell` cannot start (e.g. read-only `/run/user`), run
  `.devenv/state/venv/bin/python` with `LD_LIBRARY_PATH` from the current generated `.devenv/shell-*.sh` file. The
  `.venv` used in CI is separate. After editing `pyproject.toml`, relock with `.devenv/profile/bin/uv lock` so lockfile
  revision and platform markers match CI (`.gitlab-ci.yml`).
- **Tokenizer environments:** Use `--extra multimodal` for runtime parity checks. Keep `--group reference` in a separate
  environment for upstream fixture generation. Transformers requires `tokenizers` 0.23, while the Meristax wrappers
  compile with 1.x.
- **Minimum dependencies:** Keep the `TEST_SHARD` matrix aligned with `tests/ci_shards.py`. Run each shard with
  `.venv-minimum/bin/python` directly. A project-level `uv run` can select the locked development dependencies instead.
- **Cross-library checks:** The lock resolves Lignax from PyPI. The required preprocessing job installs Xylax
  separately. Use `XYLAX_REF` for branch candidates and run the
  [offline comparisons](docs/dev/testing.md#xylax-preprocessing) with `-o addopts=""` after prefetching both AST
  checkpoints. The default marker selection excludes encoder parity.
- [Tooling and hardware qualification](docs/dev/environment.md) includes CUDA, xdist, ONNX compatibility, Hub
  publishing, large fixtures and checkpoint pitfalls. Read the relevant section before working on those surfaces.
- **Release verification:** Run `env -u UV_PROJECT_ENVIRONMENT python tests/doctor/verify_release.py` in the development
  shell. Otherwise the skill scanner can inspect devenv's packages instead of the isolated wheel.
- **LibreYOLO26 parity:** Construct the upstream network from the checkpoint's nested `arch`. Use the top-level
  checkpoint values for evaluation thresholds and quality exponents. In particular, the deployed OBB quality exponent
  differs from the architecture default. Check preprocessing independently before comparing raw outputs. Resolve inputs
  with `meristax.vision.get_image_preprocessing_spec(variant)`. The letterbox coordinate scale is the nominal ratio
  before rounding the two raster dimensions.
- **Executable docs:** Run `pytest -n 2 tests/test_docs_snippets.py tests/test_docs_links.py tests/test_examples.py`
  inside the development shell. Each public Python fence runs offline in page order. Use `docs-test:requires=<module>`
  for optional dependencies and exercise them in the strict CI job. Put external qualifications in `docs/dev/`. Use the
  guide's `mx`-prefixed aliases. Check [developer verification](docs/dev/testing.md) for running live tests. Fragment
  links from `docs/how-to/training/index.md` need an explicit `<a id="..."></a>` at the destination. The API reference
  generator checks these separately from Markdown heading slugs.
- **Integration:** Install the Auxinax wheel in an isolated environment to qualify the entire stack. A worker that
  replaces `PYTHONPATH` cannot see a sibling import override. Count only committed updates via `update_with_status(...)`
  and `status.update_applied`. A finite loss can have a nonfinite gradient.
