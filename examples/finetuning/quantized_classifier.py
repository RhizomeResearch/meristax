"""Train an image head and select a checkpoint on synthetic stripes, offline.

With Auxinax installed, run `python examples/finetuning/quantized_classifier.py OUTPUT`
for a new directory OUTPUT. Each image contains a noisy horizontal or vertical
stripe. The file budget is 20 KiB and the allowed drop in top-1 accuracy is
one percentage point. Find the full report in OUTPUT/comparison.json.
The GPTQ fallback in this example is windowed calibration
for a standalone projection. It still uses GPTQ to fit the weights.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import auxinax.finetune as axft
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.core.ops import softmax_cross_entropy_with_integer_labels

# A distinct random stream and a stable identity for each independent image.
_SPLITS = {
    "train": (11, 128),
    "calibration": (12, 256),
    "screen": (13, 512),
    "final": (14, 2048),
}


def images(split):
    seed, count = _SPLITS[split]
    rng = np.random.default_rng(seed)
    labels = rng.integers(2, size=count, dtype=np.int32)
    center = rng.integers(6, 10, size=(count, 1))
    bars = np.abs(np.arange(16) - center) <= 1
    x = 0.6 * rng.standard_normal((count, 16, 16), dtype=np.float32)
    x += np.where(labels[:, None, None], bars[:, None, :], bars[:, :, None])
    ids = tuple(f"{seed}-{i}" for i in range(count))
    return mxq.PTQBatch(ids, jnp.asarray(x), jnp.asarray(labels))


class Classifier(eqx.Module):
    features: eqx.nn.Linear
    head: eqx.nn.Linear

    def __init__(self, *, key):
        first, last = jax.random.split(key)
        self.features = eqx.nn.Linear(256, 64, dtype=jnp.float32, key=first)
        self.head = eqx.nn.Linear(64, 2, dtype=jnp.float32, key=last)

    def __call__(self, image, *, key=None):
        return self.head(jnp.tanh(self.features(image.ravel())))


def forward(model, batch):
    return jax.vmap(model)(batch)


def train(model):
    def loss(model, state, key, inputs, labels):
        del key
        logits = forward(model, inputs)
        return softmax_cross_entropy_with_integer_labels(logits, labels).mean(), state

    data = images("train")
    plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="head"))
    steps = 8
    optimizer = axft.adamw_from_plan(
        plan, total_steps=steps, schedule="constant", base_lr=0.05
    )
    step = eqx.filter_jit(axft.make_finetune_update_step(loss, optimizer))
    params = plan.trainable
    state = axft.init_finetune_step_state(optimizer, params)
    for _ in range(steps):
        params, state, _ = step(params, state, plan.frozen, data.inputs, data.targets)
    if int(state.counters.successful_update) != steps:
        raise RuntimeError("The classifier skipped a training update.")
    return plan.combine(params)


def correct(logits, labels):
    return logits.argmax(-1) == labels


def compare(model, directory):
    return mxq.compare_ptq(
        model,
        forward,
        calibration=[images("calibration")],
        evaluation=[images("screen")],
        metric=correct,
        mode="two_stage",
        max_quality_drop=0.01,
        max_file_bytes=20 * 1024,
        holdout=lambda: [images("final")],
        directory=directory,
        provenance={"dataset": "noisy-stripes", "splits": _SPLITS},
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    trained = train(Classifier(key=jax.random.key(42)))
    result = compare(trained, directory)
    path = directory / "comparison.json"
    path.write_text(json.dumps(result.to_dict(), indent=2, allow_nan=False))
    # The report and the original architecture are enough for replay in a fresh process.
    result = mxq.PTQComparison.from_dict(json.loads(path.read_text()))
    print(result.summary())
    if result.selected is not None:
        template = Classifier(key=jax.random.key(0))
        selected = result.load_selected(template, directory=directory)
        horizontal = jnp.zeros((16, 16)).at[7:10].set(1)
        logits = mxq.call_resolved(selected, lambda m: m(horizontal))
        print(f"Confirmed top-1 accuracy {result.confirmation.score.candidate:.2%}")
        print("Predicted orientation", ("horizontal", "vertical")[int(logits.argmax())])
