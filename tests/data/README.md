# Numerical reference fixtures

The `.npz` files in this directory are checked-in outputs from pinned upstream models. Their commands, upstream
revisions, input seeds and shapes, locked library versions, expected schemas, comparison tolerances, and fixture hashes
are recorded in `reference_provenance.json`.

`model_output_references.json` is a separate, small Meristax-only regression baseline for the tiny production
model-family matrix. It detects unintended local numerical changes; it is not evidence of PyTorch/upstream parity and is
therefore never listed in `reference_provenance.json`.

The EUPE fixture retains the original generator's deterministic RNG offset: a 256×256 image was sampled before its
224×224 input. The manifest records this as `rng_discard_shape`, and `models/torch_models.py` reproduces that sequence.

## Environment

Use different environments for the runtime and upstream generators. The optional Meristax text and multimodal extras use
Tokenizers 1.x. The locked `reference` group pulls in Transformers and Tokenizers 0.23. Combining the group and either
extra fails dependency resolution.

From the repository root, choose an unsynced working directory for the two environments and generated artifacts.

```bash
work=/path/to/artifact-staging/meristax
mkdir -p "$work"
UV_PROJECT_ENVIRONMENT="$work/runtime" uv sync --locked --python 3.12 --group dev --extra multimodal
UV_PROJECT_ENVIRONMENT="$work/reference" uv sync --locked --python 3.12 --group dev --group reference
```

Run upstream generators with `"$work/reference/bin/python"` and Meristax parity checks with
`"$work/runtime/bin/python"`.

The reference group covers the tracked generators' published dependencies (`transformers>=5.18.0`, `torch`, `timm`,
`tabpfn`, `tfc-t0`), while AST waveform preprocessing runs in pure NumPy (with multi-rate resampling verified against
`ast_resampling_reference.npz`). Generating the T0-alpha reference additionally requires accepting the model's Hugging
Face access terms and authenticating with `hf auth login` or `HF_TOKEN`. TIPS and EUPE still require their separately
cloned upstream source trees; local paths must never be written into the provenance file.

For the six LibreYOLO26 references use the [pinned source and weight files](../../docs/dev/qualification/libreyolo26.md)
and the per-entry generator environment. The fixtures store raw tensors flattened in the upstream model's output order.
The generator promotes both inputs and the reference network to float64 to isolate parameter conversion errors.

## Generate and review

Never generate directly into `tests/data`. Use the exact command recorded for the fixture, replacing documented
`/path/to/...` placeholders, and target a temporary directory such as `/tmp/meristax-references`. `models/ast.py`,
`models/t0.py` and `models/tabpfn3.py` write into `tests/data` unless `--reference-dir` says otherwise, so keep the
recorded `--reference-dir`.

First validate the committed set and its provenance. The validator also requires every fixture's `identifier` (the
published variant its parity check loads) to be a variant `models/huggingface/repositories.toml` publishes:

```bash
uv run python models/validate_references.py
```

Then compare a complete candidate set:

```bash
uv run python models/validate_references.py \
  --candidate-dir /tmp/meristax-references
```

The comparison checks fixture coverage, SHA-256, keys, shapes, dtypes, maximum absolute delta, and mean absolute delta.
A delta beyond the recorded tolerance stops the review. Inspect every reported delta and the upstream release notes
before replacing a fixture. Replacement is a deliberate human action; the validator never writes into this directory.

When a fixture is accepted, update its generation command, revision, checkpoint checksum (when published), environment
versions, schema, tolerance, and new fixture SHA-256 in `reference_provenance.json` in the same change.

## TIPS tokenizer

Rebuild the pinned TIPS JSON in the reference environment. The converter needs TensorFlow Text for the original
SentencePiece IDs and masks. It checks all four combinations of lowercasing and sequence length in the runtime
interpreter before committing the staged JSON. Keep the environment path intact so the interpreter uses its own
installed dependencies.

```bash
UV_PROJECT_ENVIRONMENT="$work/reference" uv run --locked --python 3.12 --group reference \
  --with tensorflow-text==2.22.0 python models/tips_text.py --convert-tokenizer \
  --tokenizer /path/to/sentencepiece.model --tokenizer-python "$work/runtime/bin/python" \
  --output "$work/tokenizer.json"
```

The converter checks the input digest. Confirm the printed output SHA-256 matches `TOKENIZER_SHA256` in
`models/tips_text.py` before using the tokenizer for checkpoint conversion.

## EmbeddingGemma 2

`models/embeddinggemma2.py --references-only --references-out <path>` generates deterministic text, image, audio and
two-frame video inputs with upstream Transformers embeddings. It uses the Transformers tokenizer on the pinned, verified
JSON to generate reference IDs independently of the Meristax runtime. The archive stores bfloat16 results widened to
float32 so NumPy can load it without pickle. The published-model test loads all three components, checks the native
bfloat16 outputs against these references, and covers the three truncated query dimensions. Conversion also checks the
float32 outputs.

## SAM 3.1

`models/sam31_reference.py` generates the SAM 3.1 fixtures on a CUDA GPU, because the reference hard-codes CUDA in
several constructors and forward passes. It runs in its own environment, separate from `uv.lock` because the reference
requires NumPy below 2. Create it and clone the pinned reference outside any synced path:

```bash
uv venv --python 3.12 /path/to/environment
uv pip install --python /path/to/environment/bin/python -r models/sam31_reference_requirements.txt
git clone https://github.com/facebookresearch/sam3 /path/to/sam3
git -C /path/to/sam3 checkout f1647e8d0c1d280991f4d1b7d974c2704537fe66
```

Generate into a staging directory, not `tests/data`:

```bash
/path/to/environment/bin/python models/sam31_reference.py tokenizer --reference-dir /path/to/sam3 --output-dir /path/to/output
/path/to/environment/bin/python models/sam31_reference.py operators --output-dir /path/to/output
/path/to/environment/bin/python models/sam31_reference.py tiny --reference-dir /path/to/sam3 --output-dir /path/to/output
```

Each fixture must regenerate byte-identically. The `operators` and `tiny` commands also write
`provenance_fragment.json`, the entries to copy into `reference_provenance.json`. The tokenizer command needs no GPU.

`sam31_image_reference.npz` holds full-weight component outputs on one image, as seeded index subsets, and the
reference's detections for one box exemplar with no text, generated with:

```bash
/path/to/environment/bin/python models/sam31_reference.py image --checkpoint /path/to/sam3.1_multiplex.pt --image /path/to/coins.png --concept coin --output-dir /path/to/output
```

The image is `skimage/data/coins.png` (Greek coins from Pompeii, Brooklyn Museum Collection, no known copyright
restrictions), and the fixture stores it resized to 1008 x 1008. The checks run on CPU in the scheduled job. To run them
on a GPU, set `JAX_DEFAULT_MATMUL_PRECISION=highest`; the default XLA GPU matmul precision alone exceeds the 5e-4 mean
absolute error. The checks read the published checkpoints through `pretrained=True`, from the cache filled by
`models/prefetch_reference_checkpoints.py`, and skip without them unless `MERISTAX_REQUIRE_REFERENCE_CACHE=1`, which
makes a missing checkpoint fail.

The tiny clip's decision trace is in `sam3_tiny_reference.json`. Its detection and track masks are a fixed script,
because random weights produce nothing the association policy would act on; the real detector and tracker still run and
are recorded under `inputs.*` and `outputs.*`. `frames.*` holds, per pass, the scripted detections and tracks, what the
tracker computed before the script replaced its masks (`raw_track_*`), and what each state stored once the frame was
executed (`maskmem_features`, `obj_ptr`, `pred_masks`, `object_score_logits`). `points.*` holds the singleton state of
the object added with points.

`sam3_tiny_occlusion_reference.npz` and its JSON companion cover occlusion suppression, which no clip tried for the
full-weight fixture triggers. Two tracks go empty on different frames and then land on one mask, so the reference
suppresses the more recently occluded object. The `tiny` command writes it along with the tiny clip.

The hosted full-weight video fixture is `sam31/sam31_video_reference.safetensors` in the
`RhizomeResearch/meristax-test-fixtures` dataset: the 48 preprocessed frames, the concept's token ids, the reference's
decision trace (string entries such as `decisions` are kept in the `safetensors` metadata, which holds single strings
only), and the masks and IDs it emits per frame. `tests/cases/sam31_video_fixture.py` pins its commit (`REVISION`) and
SHA-256 and reads it. The clip is
"[Pigeon feeding, Jardim da Estrela, 2025 01](https://commons.wikimedia.org/wiki/File:Pigeon_feeding,_Jardim_da_Estrela,_2025_01.webm)"
(CC0), non-square, with several objects of one concept and one track removed as unmatched. Decode 48 frames, every
second one, from 13 s, and write the float32 fixture with the concept `pigeon`:

```bash
ffmpeg -ss 13 -i Pigeon_feeding.webm -vf "select='not(mod(n\,2))',setpts=N/TB,scale=640:-2" -fps_mode passthrough \
  -frames:v 48 -start_number 0 -q:v 2 frames/%05d.jpg
/path/to/environment/bin/python models/sam31_reference.py video --checkpoint /path/to/sam3.1_multiplex.pt --frames-dir frames --concept pigeon --output-dir /path/to/output
uv run python tests/cases/sam31_video_fixture.py /path/to/output/sam31_video_reference.npz /path/to/output/sam31_video_reference.safetensors
```

The conversion is byte-identical for equal arrays. A new fixture needs a new upload to the dataset, with the commit
pinned as `REVISION` and the digest as `SHA256`.

`sam31_video_exemplar_reference.npz` holds seeded subsets of the reference's detector masks and boxes on the first four
frames of that clip, for one box exemplar on frame 0. The box is on a pigeon the text-prompted run detected on frame 0:

```bash
/path/to/environment/bin/python models/sam31_reference.py video-exemplar --checkpoint /path/to/sam3.1_multiplex.pt --frames-dir frames --box 0.1906 0.2472 0.1219 0.2611 --output-dir /path/to/output
```

The harness fails when a kept detection probability, a detection-track overlap, a box center or a track probability lies
within 1e-3 of its threshold, except in the `video-exemplar` run, which does not assert these margins. The `video` run
also fails when the clip does not trigger an addition, an unmatched removal, a reconditioning and a confirmation;
suppression is covered by the tiny occlusion fixture. To run the checks on a GPU, set
`JAX_DEFAULT_MATMUL_PRECISION=highest` as for the image fixture.

## LoftQ (`loftq_peft_reference.json`)

`loftq_peft_reference.json` is an upstream parity baseline for `meristax.quantize.apply_loftq`, generated on CPU from
Hugging Face `peft==0.19.0`'s `loftq_init` using PEFT's native CPU `NFQuantizer` (which matches the NF4 codebook in
`lignax.formats.get("nf4")`; `peft>=0.20` removed CPU `NFQuantizer`).

Schema:

- `metadata`: generator metadata (`peft_version`, `torch_version`, `seed`, `format`, `block_size`, `rank`, `shape`).
- `cases`: mapping `"1"` (`num_iters=1`) and `"5"` (`num_iters=5`), each recording `num_iters`, `weight` (initial
  float32 `[32, 64]` weight matrix sampled with `numpy.random.default_rng(0)`), `q_dequant`, `lora_A`, `lora_B`, and
  `reconstruction_mse` (`mean((weight - (q_dequant + lora_B @ lora_A)) ** 2)`).

Regenerate into a staging path with an isolated CPU environment holding `peft==0.19.0` and `torch`:

```bash
uv run --with "peft==0.19.0" --with torch python -c '
import json, numpy as np, torch, peft
import peft.utils.loftq_utils as lu
lu.is_bnb_4bit_available = lambda: False
w_np = np.random.default_rng(0).standard_normal((32, 64)).astype(np.float32)
cases = {}
for iters in (1, 5):
    q, b, a = lu.loftq_init(torch.from_numpy(w_np.copy()), num_bits=4, reduced_rank=4, num_iter=iters)
    q_np, a_np, b_np = q.float().numpy(), a.float().numpy(), b.float().numpy()
    recon = q_np + b_np @ a_np
    cases[str(iters)] = {
        "num_iters": iters, "weight": w_np.tolist(), "q_dequant": q_np.tolist(),
        "lora_A": a_np.tolist(), "lora_B": b_np.tolist(),
        "reconstruction_mse": float(np.mean((w_np - recon) ** 2)),
    }
out = {
    "metadata": {
        "peft_version": peft.__version__, "torch_version": torch.__version__,
        "seed": 0, "format": "nf4", "block_size": 64, "rank": 4, "shape": [32, 64],
    },
    "cases": cases,
}
open("/tmp/loftq_peft_reference.json", "w").write(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")
'
```

## Quantized checkpoint wire format (`quantized_checkpoint_v0_1_reference.json`)

`quantized_checkpoint_v0_1_reference.json` is a frozen packed `W4A8` checkpoint of the `_TinyMLP` model in
`tests/quantize/test_quantized_checkpoints.py`, written with `lignax==0.1.2` by the last Meristax revision that depended
on it. It pins the wire format: later releases must load it, reproduce its outputs, and save it back to the same tensors
and fingerprint. Replace it only for a deliberate, versioned format change.

Schema:

- `metadata`: `lignax_version` of the writer.
- `config_json`: exact `config.json` text, with the `quantization` manifest (`schema_version` 1) and its `fingerprint`.
- `model_safetensors_base64`: exact `model.safetensors` bytes.
- `inputs`, `outputs`: one float32 `[4, 32]` batch and the `[4, 10]` outputs of the quantized model.

`lignax` 0.1.2 is not on PyPI, so regenerate from its source revision `aab5c04` and from the Meristax sources that
precede the `lignax>=0.2.0` requirement. Run from the Meristax Git repository with the `lignax` repository beside it:

```bash
stage="$(mktemp -d)"
mkdir "$stage/lignax" "$stage/meristax"
upgrade="$(git log --format=%H -S'lignax>=0.2.0' -- pyproject.toml | tail -n 1)"
git -C ../lignax archive aab5c04 | tar -x -C "$stage/lignax"
git archive "$upgrade^" src tests | tar -x -C "$stage/meristax"
uv pip install --no-deps --target "$stage/site" "$stage/lignax"
PYTHONPATH="$stage/site:$stage/meristax/src:$stage/meristax" uv run --no-sync python -P - "$stage" <<'PYTHON'
import base64, json, sys
from pathlib import Path
import jax, jax.random as jr, lignax, numpy as np
import meristax.quantize as mxq
from meristax.serialization import save_model
from tests.quantize.test_quantized_checkpoints import _TinyMLP

stage = Path(sys.argv[1])
model = _TinyMLP(in_dim=32, hidden_dim=32, out_dim=10, key=jr.key(0))
weights = mxq.weight_plan(model, lignax.presets.w4_per_channel, min_in_features=32)
model = lignax.convert(lignax.prepare(model, weights))
activations = mxq.activation_plan(model, lignax.presets.a8_static_per_tensor)
batches = jr.normal(jr.key(1), (2, 4, 32))
model, _ = mxq.calibrate_activations(model, activations, lambda m, x: jax.vmap(m)(x), list(batches))
outputs = mxq.call_resolved(model, lambda m: jax.vmap(m)(batches[0]))
checkpoint = save_model(stage / "checkpoint", model, {})
out = {
    "metadata": {"lignax_version": lignax.__version__},
    "config_json": (checkpoint / "config.json").read_text(),
    "model_safetensors_base64": base64.b64encode((checkpoint / "model.safetensors").read_bytes()).decode(),
    "inputs": np.asarray(batches[0]).tolist(),
    "outputs": np.asarray(outputs).tolist(),
}
path = stage / "quantized_checkpoint_v0_1_reference.json"
path.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")
print(path)
PYTHON
```
