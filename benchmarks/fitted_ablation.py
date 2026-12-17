"""Separate precision ranking, block reconstruction and fixed-code recovery.

Run `python -m benchmarks.fitted_ablation --seeds 20` with Auxinax and `lignax[milp]`.
Four equal-size projections allow two W8 upgrades over W4. The synthetic
task reads the first output coordinate of a two-block teacher. Every ranking
uses the same 32 examples, followed by a common GPTQ refit on all 32.
Only the masked ranking feeds the MSE and Fisher reconstruction arms.
Choose one scale learning rate for both arms on a separate development
split using the common GPTQ model. Charge those pilot updates separately.
Enumerating test errors measures hindsight regret after all choices freeze.
"""

import hashlib
import itertools
import json
import math
from argparse import ArgumentParser
from dataclasses import replace
from time import perf_counter

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
from benchmarks.reconstruction_rollback import _forward, _resolved, validation_veto
from lignax import allocate

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.quantize._paths import node_at, with_leaves

_SPECS = {"w4": lignax.presets.w4_per_channel, "w8": lignax.presets.w8_per_channel}


@eqx.filter_jit
def _readout(model, rows):
    return _resolved(model, rows)[:, 0]


def _masked_error(model, rows, targets, valid):
    """Reduce sums over unequal chunks, excluding padding before arithmetic."""
    count = int(valid.sum())
    if not count:
        raise ValueError("No valid scoring rows.")
    total = 0.0
    for i in range(0, len(rows), 6):
        part = slice(i, i + 6)
        mask = valid[part]
        x = np.where(mask[:, None], rows[part], 0)
        y = np.where(mask, targets[part], 0)
        error = _readout(model, jnp.asarray(x)) - y
        total += float(jnp.sum(jnp.where(mask, error, 0) ** 2))
    return total / count


def _fit(model, batches):
    plans = {
        name: mxq.weight_plan(model, spec, min_in_features=1)
        for name, spec in _SPECS.items()
    }
    stats = mxq.collect_input_stats(model, _forward, batches, plan=plans["w4"])
    # A floating prefix and no bias correction make these fits separable.
    return stats, {
        name: mxq.quantize_weights(model, plan, stats=stats)[0]
        for name, plan in plans.items()
    }


def _masked_table(model, table, fit, score):
    """Measure one fitted substitution at a time through the whole model."""
    _, fitted = _fit(model, fit)
    target = np.asarray(_readout(model, score))
    rows = np.pad(np.asarray(score), ((1, 1), (0, 0)), constant_values=np.nan)
    targets = np.pad(target, 1, constant_values=np.nan)
    valid = np.pad(np.ones(len(score), bool), 1)
    with np.testing.assert_raises_regex(ValueError, "No valid scoring rows"):
        _masked_error(model, rows, targets, np.zeros_like(valid))
    groups = []
    for group in table.groups:
        (path,) = group.members
        candidates = []
        for candidate in group.candidates:
            weight = node_at(fitted[candidate.choice_id], path)
            net = with_leaves(model, {path: weight})
            error = _masked_error(net, rows, targets, valid)
            direct = np.mean((np.asarray(_readout(net, score)) - target) ** 2)
            np.testing.assert_allclose(error, direct, rtol=2e-4, atol=1e-10)
            candidates.append(replace(candidate, damage=error))
        groups.append(replace(group, candidates=tuple(candidates)))
    excluded = {g.group_id: int((~valid).sum()) for g in groups}
    return replace(
        table,
        metric="masked_readout_mse",
        groups=tuple(groups),
        metadata={**table.metadata, "score_excluded_rows": excluded},
    )


def _select(table, budget):
    feasible = {
        tuple(c.choice_id for c in options): math.fsum(c.damage for c in options)
        for options in itertools.product(*(g.candidates for g in table.groups))
        if sum(c.costs["storage_bits"] for c in options) <= budget
    }

    def damage(result):
        return feasible[tuple(result.choices[g.group_id] for g in table.groups)]

    exact = allocate.allocate_milp(
        table, budgets={"storage_bits": budget}, mip_rel_gap=0
    )
    hull = allocate.allocate_lp_hull(table, budget=budget)
    assert damage(exact) == min(feasible.values())
    gains = {}
    for group in table.groups:
        scores = {c.choice_id: c.damage for c in group.candidates}
        gains[group.group_id] = scores["w4"] - scores["w8"]
    return exact, {
        "w8_gain_order": sorted(gains, key=gains.get, reverse=True),
        "choices": exact.choices,
        "hull_excess_damage": damage(hull) - damage(exact),
        "table_sha256": table.fingerprint(),
    }


def _recover(model, batches, paths, lr):
    import auxinax.finetune as axft

    def loss(net, state, key, rows, target):
        return jnp.mean((_readout(net, rows) - target) ** 2), state

    plan = mxft.prepare_finetune(
        mxq.prepare_fixed_codes(model), trainable=mxft.quant_scales_trainable_spec()
    )
    # Scaling the last matrix by t gives t * (y - bias) + bias. Check the
    # training pullback at t = 1 against the hard model's scalar readout.
    rows, target = batches[0]
    head = model.layers[-1].layers[-1]
    y = _readout(model, rows)
    expected = 2 * jnp.mean((y - target) * (y - head.bias[0]))
    grad = eqx.filter_grad(
        lambda p: loss(plan.combine(p), None, None, rows, target)[0]
    )(plan.trainable)
    actual = jnp.vdot(grad.layers[-1].layers[-1].weight.scale, head.weight.scale)
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=1e-8)

    bundle = axft.adamw_from_plan(
        plan,
        total_steps=len(batches),
        base_lr=lr,
        schedule="constant",
        weight_decay=0.0,
    )
    params = plan.trainable
    state = axft.init_finetune_step_state(bundle, params)
    step = eqx.filter_jit(axft.make_finetune_update_step(loss, bundle))
    for batch in batches:
        params, state, info = step(params, state, plan.frozen, *batch)
        assert bool(info.update_applied)
    assert int(state.counters.successful_update) == len(batches)
    hard = mxq.freeze_codes(plan.combine(params))
    for path in paths:
        np.testing.assert_array_equal(
            node_at(hard, path).values, node_at(model, path).values
        )
    return hard


def _pilot(model, initial, paths, batches, control):
    # Adam steps physical scales. For the second rate, a move of one learning
    # rate per step would shift even the largest code by at most half a bin.
    def rate(q):
        fmt = q.encoding.format
        return float(q.scale.min()) / (2 * len(batches) * max(-fmt.qmin, fmt.qmax))

    start = perf_counter()
    target = _readout(model, control)

    def error(net):
        return float(jnp.mean((_readout(net, control) - target) ** 2))

    rates = (1e-4, min(rate(node_at(initial, path)) for path in paths))
    scores = {lr: error(_recover(initial, batches, paths, lr)) for lr in rates}
    return {
        "initial_dev_mse": error(initial),
        "dev_mse_by_lr": {str(lr): value for lr, value in scores.items()},
        "lr": min(scores, key=scores.get),
        "seconds": perf_counter() - start,
    }


def run(seed=0):
    model = eqx.nn.Sequential(
        [
            eqx.nn.MLP(8, 8, 16, 1, activation=jnp.tanh, dtype=jnp.float32, key=k)
            for k in jax.random.split(jax.random.key(seed), 2)
        ]
    )
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((208, 8), dtype=np.float32)
    rows = z[:, :3] @ rng.standard_normal((3, 8), dtype=np.float32) + 0.1 * z
    fit, control, tune, test = map(jnp.asarray, np.split(rows, (32, 48, 80)))
    chunks = list(jnp.split(fit, 4))
    batches = [
        mxq.PTQBatch([str(i * 8 + j) for j in range(8)], x)
        for i, x in enumerate(chunks)
    ]
    start = perf_counter()
    stats, fitted = _fit(model, chunks)
    proxy = mxq.score_sensitivity(model, _SPECS, stats=stats, min_in_features=1)
    full = mxq.score_fitted(model, _SPECS, _forward, batches, min_in_features=1)
    split = mxq.score_fitted(
        model,
        _SPECS,
        _forward,
        batches[:2],
        score_batches=batches[2:],
        min_in_features=1,
    )
    masked = _masked_table(model, split, chunks[:2], fit[16:])
    tables = {"rtn": proxy, "gptq": full, "split": split, "masked": masked}
    fixed = full.metadata["fixed_storage_bits"]
    total = sum(lignax.tree_nbytes(net, packed=True) for net in fitted.values()) // 2
    ranking = {}
    selected = {}
    for name, table in tables.items():
        result, ranking[name] = _select(table, total * 8 - fixed)
        selected[name] = result
    ranking_seconds = perf_counter() - start

    # Rebuild from JSON without invoking the experimental score function.
    allocation = allocate.AllocationResult.from_json(selected["masked"].to_json())
    saved = allocate.SensitivityTable.from_json(masked.to_json())
    plan = mxq.allocation_to_quant_plan(model, allocation, saved, _SPECS)
    initial, _ = mxq.quantize_weights(model, plan, stats=stats)
    paths = tuple(allocation.choices)
    assert len(paths) == 4 and lignax.tree_nbytes(initial, packed=True) == total
    bad = eqx.tree_at(
        lambda m: m.layers[0].layers[-1].bias, initial, replace_fn=lambda b: b + 100
    )
    restored, decisions = validation_veto(model, initial, bad, control)
    assert not decisions[0].kept_proposal and eqx.tree_equal(restored, initial)

    targets = [(x, _readout(model, x)) for x in jnp.split(tune, 4)]
    pilot = _pilot(model, initial, paths, targets, control)
    arms = {}
    reconstruction = {}
    for loss in ("mse", "fim"):
        start = perf_counter()
        hard, report = mxq.reconstruct_blocks(
            model,
            plan,
            _forward,
            chunks,
            warm_start=initial,
            config=mxq.ReconstructionConfig(
                loss=loss,
                num_steps=100,
                fim_rank=2,
                micro_batch_size=4,
                replay_chunk_size=8,
            ),
            loss_fn=(lambda m, x: jnp.sum(_forward(m, x)[:, 0]))
            if loss == "fim"
            else None,
        )
        jax.block_until_ready(hard)
        elapsed = perf_counter() - start
        trained = _recover(hard, targets, paths, pilot["lr"])
        jax.block_until_ready(trained)
        reconstruction[loss] = {
            "blocks": [b.status for b in report.blocks],
            "fit_seconds": elapsed,
            "recovery_seconds": perf_counter() - start - elapsed,
        }
        arms[loss] = hard, trained

    target = _readout(model, test)

    def error(net):
        return float(jnp.mean((_readout(net, test) - target) ** 2))

    # Enumerate actual model errors separately from additive score optimality.
    errors = {}
    for upgrades in itertools.combinations(paths, 2):
        net = with_leaves(
            model,
            {
                path: node_at(fitted["w8" if path in upgrades else "w4"], path)
                for path in paths
            },
        )
        assert lignax.tree_nbytes(net, packed=True) == total
        errors[frozenset(upgrades)] = error(net)
    oracle = min(errors.values())
    for name, result in selected.items():
        score = errors[frozenset(p for p, c in result.choices.items() if c == "w8")]
        ranking[name].update(test_mse=score, regret=score - oracle)
    np.testing.assert_allclose(error(initial), ranking["masked"]["test_mse"], rtol=1e-5)
    for loss, (hard, trained) in arms.items():
        reconstruction[loss].update(
            hard_test_mse=error(hard), tuned_test_mse=error(trained)
        )
    return {
        "seed": seed,
        "backend": jax.default_backend(),
        "jax": jax.__version__,
        "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
        "packed_bytes": total,
        "fixed_bytes": fixed // 8,
        "oracle_mse": oracle,
        "ranking_seconds": ranking_seconds,
        "ranking": ranking,
        "pilot": pilot,
        "reconstruction": reconstruction,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=1, help="Run seeds 0 through N-1")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    with jax.default_matmul_precision("highest"):
        for seed in range(args.seeds):
            print(json.dumps(run(seed), allow_nan=False, sort_keys=True), flush=True)
