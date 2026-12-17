"""Measure an independent validation veto on fit-approved hard W4 blocks.

Run `python benchmarks/reconstruction_rollback.py` from the Meristax checkout.
One fit row stresses overfitting. The 16-row control uses the same teacher
and validation rows. Both freeze their choices before seeing the test rows.
Timings include compilation on cache misses. The reported veto time covers
one extra pass, excluding the stale-prefix control and final evaluation.

The optimizer uses AdaRound (https://proceedings.mlr.press/v119/nagel20a.html)
and asymmetric block replay as in BRECQ (https://arxiv.org/abs/2102.05426v1,
https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/block_recon.py#L8-L96).
The veto and stale-prefix control are local experiments on tiny random MLPs.
They measure how decisions interact, with no claim about task accuracy.
"""

import json
import math
from dataclasses import asdict, dataclass
from time import perf_counter

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np

import meristax.quantize as mxq


@dataclass(frozen=True)
class Decision:
    initial_mse: float
    proposal_mse: float | None
    kept_proposal: bool


def _forward(model, rows):
    return jax.vmap(model)(rows)


def _resolved(model, rows):
    return mxq.call_resolved(model, lambda m: _forward(m, rows))


@eqx.filter_jit
def _compare(reference, initial, proposal, target, prefix):
    target = _forward(reference, target)
    before = _resolved(initial, prefix)
    after = _resolved(proposal, prefix)
    errors = jnp.stack([jnp.mean(jnp.square(y - target)) for y in (before, after)])
    return target, before, after, errors


def validation_veto(teacher, initial, fitted, rows, *, stale_prefix=False):
    """Reuse the returned blocks. Fit rollbacks already equal their initial blocks.

    Each block compares two hard roundings on the same input. The negative
    control keeps feeding downstream blocks the original fit-only activations
    even when validation has just rejected an upstream proposal.
    """
    if len(rows) == 0:
        raise ValueError("The validation veto needs at least one row.")
    target = prefix = rows
    selected, decisions = [], []
    for ref, base, candidate in zip(
        teacher.layers, initial.layers, fitted.layers, strict=True
    ):
        target, before, after, errors = _compare(ref, base, candidate, target, prefix)
        start, end = map(float, jax.device_get(errors))
        if not math.isfinite(start):
            raise ValueError("The initial validation MSE must be finite.")
        finite = math.isfinite(end)
        keep = finite and end < start
        decisions.append(Decision(start, end if finite else None, keep))
        selected.append(candidate if keep else base)
        prefix = after if keep or stale_prefix else before
    return eqx.nn.Sequential(selected), decisions


def _fit_and_veto(teacher, initial, plan, fit, validation):
    config = mxq.ReconstructionConfig(num_steps=600)
    jax.block_until_ready((teacher, initial, fit, validation))
    start = perf_counter()
    fitted, report = mxq.reconstruct_blocks(
        teacher, plan, _forward, [fit], warm_start=initial, config=config
    )
    jax.block_until_ready(fitted)
    fit_seconds = perf_counter() - start

    start = perf_counter()
    chosen, decisions = validation_veto(teacher, initial, fitted, validation)
    veto_seconds = perf_counter() - start
    stale, stale_decisions = validation_veto(
        teacher, initial, fitted, validation, stale_prefix=True
    )
    models = {"rtn": initial, "fit_only": fitted, "veto": chosen, "stale_prefix": stale}
    result = {
        "fit_rows": len(fit),
        "validation_rows": len(validation),
        "steps_per_block": config.num_steps,
        "fit_seconds": fit_seconds,
        "veto_seconds": veto_seconds,
        "blocks": [
            {
                "path": entry.block_path,
                "fit_status": entry.status,
                "fit_initial_mse": entry.initial_loss,
                "fit_hard_mse": entry.final_hard_loss,
                "vetoed": entry.status == "reconstructed"
                and not decision.kept_proposal,
                "validation": asdict(decision),
                "stale_prefix": asdict(control),
            }
            for entry, decision, control in zip(
                report.blocks, decisions, stale_decisions, strict=True
            )
        ],
    }
    return models, result


@eqx.filter_jit
def _test_mse(model, rows, target):
    return jnp.mean(jnp.square(_resolved(model, rows) - target))


def run(seed):
    teacher = eqx.nn.Sequential(
        [
            eqx.nn.MLP(8, 8, 16, 1, activation=jnp.tanh, dtype=jnp.float32, key=key)
            for key in jax.random.split(jax.random.key(seed), 3)
        ]
    )
    plan = mxq.weight_plan(
        teacher, lignax.presets.w4_per_channel, min_in_features=1, include_head=True
    )
    initial, _ = mxq.quantize_weights(
        teacher, plan, config=mxq.WeightPTQConfig(method="rtn")
    )
    rng = np.random.default_rng(seed)

    def draw(n):
        return jnp.asarray(rng.standard_normal((n, 8), dtype=np.float32))

    fit, validation = draw(16), draw(128)
    trials = [
        _fit_and_veto(teacher, initial, plan, fit[:n], validation) for n in (1, 16)
    ]
    test = draw(512)
    target = _forward(teacher, test)
    for models, result in trials:
        result["test_rows"] = len(test)
        result["test_mse"] = {
            name: float(_test_mse(model, test, target))
            for name, model in models.items()
        }
    return [result for _, result in trials]


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "backend": jax.default_backend(),
                "jax": jax.__version__,
                "equinox": eqx.__version__,
                "numpy": np.__version__,
                "by_seed": {seed: run(seed) for seed in range(10)},
            },
            allow_nan=False,
            indent=2,
        )
    )
