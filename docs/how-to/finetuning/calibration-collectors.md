# Calibration Collectors

Calibration collectors accumulate the activation statistics that EVA initialization and RegMean merging consume, in
bounded memory and without a training loop. They are pure state transitions: you run the model, capture the inputs of
the layers you care about, and feed them to `update_calibration_collector`; Meristax installs no hooks and never calls
the model. The finalized `CalibrationArtifact`s carry their provenance (checkpoint hash, data fingerprint, sample count)
and can be saved as pickle-free `calibration.json` and `calibration.safetensors` files. To calibrate a model for
quantization, see [Calibration data](../calibration.md) instead.

## Collector kinds

| Kind                    |    Centering | Default normalization | Statistic                                            | Consumer         |
| ----------------------- | -----------: | --------------------: | ---------------------------------------------------- | ---------------- |
| `activation_covariance` | configurable |   `"sample_mean"` (N) | `covariance`, features by features                   | `apply_eva_lora` |
| `activation_svd`        | configurable |   `"sample_mean"` (N) | top directions, singular values and `total_variance` | `apply_eva_lora` |
| `input_covariance`      |           no |        `"sum"` (none) | `input_covariance` = `X.T @ X`, input by input       | `regmean_merge`  |

Centered covariance uses the population denominator `N`, so a centered single sample gives the zero matrix.
`activation_svd` takes the eigendecomposition of the covariance and refuses to finalize when `rank` exceeds the
effective sample count (centering consumes one degree of freedom). `input_covariance` must be uncentered: RegMean needs
the raw Gram matrix that multiplies `(out, in)` weights.

## Collect statistics

The example captures the inputs of every linear layer of a small MLP. Each logical ID names what the statistic belongs
to and is bound to its input width when the collector is created: EVA expects the target module path (`layers.0`), and
RegMean the matrix weight (`layers.0.weight`).

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft

model = eqx.nn.MLP(in_size=8, out_size=4, width_size=16, depth=2, key=jr.PRNGKey(0))
batches = [jr.normal(key, (32, 8)) for key in jr.split(jr.PRNGKey(1), 3)]


def linear_inputs(model, x):
    """Map each linear layer's module path to the input it receives."""
    inputs = {}
    for index, layer in enumerate(model.layers):
        inputs[f"layers.{index}"] = x
        x = layer(x)
        if index < len(model.layers) - 1:
            x = model.activation(x)
    return inputs


state = mxft.initialize_calibration_collector(
    kind="activation_svd",
    logical_parameter_dims={f"layers.{i}": layer.in_features for i, layer in enumerate(model.layers)},
    base_checkpoint_hash="sha256:base-weights-digest",
    data_fingerprint="sha256:preprocessing-and-calibration-data",
    centered=True,
    rank=4,
)

update = eqx.filter_jit(mxft.update_calibration_collector)
for batch in batches:
    named_inputs = jax.vmap(linear_inputs, in_axes=(None, 0))(model, batch)
    state = update(state, named_inputs, sample_count=batch.shape[0])

artifacts = mxft.finalize_calibration_collector(state)
svd = artifacts["layers.1"].statistics
print(artifacts["layers.1"].sample_count, svd["right_singular_vectors"].shape)  # 96 (4, 16)
```

One sample is one row after flattening every leading axis of a value, so token sequences `(batch, tokens, features)`
work unchanged. Each update needs exactly one of:

- `sample_count`, the number of rows, when every row is valid; or
- `sample_mask`, a boolean array shaped like the value without its feature axis, where `True` keeps a row (padding is
  `False`). Pass one mask for all IDs or a mapping per ID.

```python
padded = jnp.concatenate([batches[0], jnp.zeros((8, 8))])  # 8 padding rows
valid = jnp.arange(40) < 32
named_inputs = jax.vmap(linear_inputs, in_axes=(None, 0))(model, padded)
masked_state = mxft.update_calibration_collector(state, named_inputs, sample_mask=valid)
```

`update_calibration_collector` is jit-compatible, as above. `combine_calibration_collectors(left, right)` merges partial
states (Chan's parallel update), for example from separate hosts or data shards; it rejects states that differ in
logical schema, checkpoint hash, data fingerprint, kind, centering, dtype, rank, normalization, or reduction label.
`distributed_reduction` only records how you reduced across devices; the collector performs no collective.

## Initialize LoRA with EVA

`apply_eva_lora` takes one calibration artifact per target module path. The collector example above retains four
directions per layer. Giving the three layers a total budget of eight lets EVA choose where the extra capacity goes.

```python
eva_model = mxft.apply_eva_lora(
    model,
    mxft.EVAInitializerConfig(rank_budget=8, per_layer_min_rank=1, activation_centering=True),
    activation_artifacts=artifacts,
    key=jr.PRNGKey(2),
    target=mxft.TargetSpec(predicate=mxft.is_linear),
)
ranks = mxft.lora_rank_groups(eva_model)
assert sum(ranks.values()) == 8
assert all(1 <= rank <= 4 for rank in ranks.values())
```

EVA reserves the per-layer minimum, then takes the highest explained variance ratios across layers, subject to
`per_layer_max_rank` and available directions. With `n` observations, at most `n` directions are available, or `n - 1`
when centered, even when the covariance has more eigenvectors. An impossible minimum raises `ValueError`. Exact ties
favor the lexicographically earlier module path. Layers allocated zero ranks stay unwrapped. A budget above the
available capacity leaves the excess unused.

For each layer, the score of direction `i` is `singular_values[i] ** 2 / total_variance`.
[PEFT's incremental PCA](https://github.com/huggingface/peft/blob/main/src/peft/utils/incremental_pca.py) uses the same
denominator for centered observations. With zero total variance all scores are zero.

- A covariance artifact needs one eigendecomposition. The eigenvectors give the rows of `A`.
- An SVD artifact already contains the directions. The collector stores `total_variance` as the trace of the full matrix
  before truncation, using the same normalization as the squared singular values. An imported spectrum without this
  field uses the sum of its supplied squared singular values. For a truncated spectrum that can change rank allocation.
  Supply the original trace for comparable scores across layers.
- Raw arrays of shape `(..., in_features)` need one dense SVD after flattening the leading axes.
  `activation_centering=True` subtracts the feature means on raw inputs and requires `centered=True` on precomputed
  statistics. The default consumes precomputed directions as supplied.

Rank allocation reads each layer's scores on the host. Run it before compiling the training step. See
[method defaults](../../reference/method-defaults.md#low-rank-updates-and-initialization) for the differences from
[incremental EVA](https://arxiv.org/html/2410.07170v5).

## Merge with RegMean

For RegMean, collect `input_covariance` per model, with logical IDs naming the weights. `regmean_merge` takes one
covariance PyTree per model, shaped like the model; place each artifact at its weight and the merge reads its Gram
matrix (`mxft.input_covariance_from_artifact`). Leaves without one, such as biases, are averaged.

```python
model_b = eqx.nn.MLP(in_size=8, out_size=4, width_size=16, depth=2, key=jr.PRNGKey(3))
weight_ids = [f"layers.{i}.weight" for i in range(len(model.layers))]


def input_covariances(model):
    state = mxft.initialize_calibration_collector(
        kind="input_covariance",
        logical_parameter_dims={wid: layer.in_features for wid, layer in zip(weight_ids, model.layers)},
        base_checkpoint_hash="sha256:base-weights-digest",
        data_fingerprint="sha256:preprocessing-and-calibration-data",
    )
    for batch in batches:
        inputs = jax.vmap(linear_inputs, in_axes=(None, 0))(model, batch)
        inputs = {f"{path}.weight": value for path, value in inputs.items()}
        state = mxft.update_calibration_collector(state, inputs, sample_count=batch.shape[0])
    return mxft.finalize_calibration_collector(state)


def covariance_tree(model, artifacts):
    weights = lambda m: [layer.weight for layer in m.layers]
    return eqx.tree_at(weights, model, [artifacts[wid] for wid in weight_ids])


covariances_a, covariances_b = input_covariances(model), input_covariances(model_b)
merged = mxft.regmean_merge(
    [model, model_b],
    [covariance_tree(model, covariances_a), covariance_tree(model_b, covariances_b)],
)
```

[Model merging](../../research/model-merging.md) covers the RegMean options and the other merge methods.

## Save and load artifacts

Artifact sets are saved to a directory holding `calibration.json` (format `meristax.finetune.calibration`) and
`calibration.safetensors`, like fine-tuning bundles. Saving and loading validate logical IDs, statistic shapes,
checkpoint hashes, data fingerprints, accumulation dtypes, and reduction metadata:

```python
mxft.save_calibration_artifacts("eva-calibration", artifacts)
restored = mxft.load_calibration_artifacts("eva-calibration")
assert restored.keys() == artifacts.keys()
```

## Cost

For an input width `d`, each logical ID keeps an int32 count, a length-`d` mean, and a `d` by `d` centered sum, whatever
the requested SVD rank; no samples are retained. With float32 accumulation that is `4 * (1 + d + d²)` bytes per ID
(about 2.4 MB at `d = 768`, 67 MB at `d = 4096`), and SVD finalization does full-rank work before truncating. Pass
`accumulation_dtype=jnp.float64` (with `JAX_ENABLE_X64=1`) for wider accumulation.

Dense SVD and eigenvalue solvers require complete matrix axes. On an explicit mesh Meristax temporarily replicates a
partitioned solver input on each device. Budget for the whole matrix at FP32 or wider, its decomposition and backend
workspace on every device. For large sample counts, feed bounded batches to a collector and pass saved SVD directions to
EVA. Set `per_layer_max_rank` to cap the candidate directions retained while allocating ranks.

Tests at widths 2–4 compare streaming, chunked, combined, masked, eager, and jit updates against direct computation at
`1e-6` absolute tolerance. Other collectors (Fisher, quantization residuals, sketched or sharded statistics) are not
provided.
