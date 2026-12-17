"""Compare INT4 recovery strategies on a tiny offline classification problem.

Run with the optional Auxinax checkout installed. See the quantized recovery guide
for applying the same boundary, checkpoint and conversion checks to a real model.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from time import perf_counter

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.core.ops import softmax_cross_entropy_with_logit_targets
from meristax.serialization import load_weights, save_model

try:
    import auxinax.finetune as axft
except ModuleNotFoundError as exc:
    if exc.name != "auxinax":
        raise
    raise ImportError("Install auxinax>=3 alongside meristax and lignax.") from exc


_UPDATES = 4
_FREEZE = 3
_MICROBATCHES = 2
_FULL = mxft.TrainableSpec(mode="full")
_ADAPTERS = mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False)


def _prepare(model):
    spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(lignax.ScaleLevel(lignax.Block(-1, 16), symmetric=False),),
        ),
        range=lignax.Learned(init="minmax", grad_scale="lsq"),
    )
    return lignax.prepare(model, mxq.weight_plan(model, spec, min_in_features=16))


@eqx.filter_jit
def _predict(model, inputs):
    return mxq.call_resolved(model, lambda m: jax.vmap(m)(inputs)).astype(jnp.float32)


def _loss(model, state, key, inputs, targets, probe):
    del key
    logits = _predict(model, inputs)
    loss = softmax_cross_entropy_with_logit_targets(logits, targets).mean()
    # This zero-valued control can overflow the FP16 pullback while the loss stays finite.
    y = logits[0, 0]
    return loss + probe * (y - jax.lax.stop_gradient(y)), state


def _optimizer(plan, *, project=False):
    return axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(name="adamw", base_lr=1e-3, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=_UPDATES),
        group_rules=axft.qat_group_rules(
            latent_weight_decay=0.0,
            scale_lr_multiplier=0.5,
            zero_point_lr_multiplier=0.25,
            freeze_scales_after_steps=_FREEZE,
        ),
        accumulation=axft.AccumulationConfig(steps=_MICROBATCHES),
        precision=axft.fp16_mixed_precision(static_loss_scale=8.0),
        project_params_fn=lignax.clip_latent if project else None,
        project_params_takes_frozen=project,
    )


def _step(bundle):
    return eqx.filter_jit(axft.make_finetune_update_step(_loss, bundle))


def _train(plan, step, batches, params, state, *, overflow=False):
    for i, batch in enumerate(batches):
        inject = overflow and i == len(batches) - 1
        probe = jnp.float32(1e5 if inject else 0)
        params, state, info = step(params, state, plan.frozen, *batch, probe)
        assert bool(jnp.isfinite(info.value))
        assert bool(info.grads_finite) != inject
        assert bool(info.update_applied) == (
            (i + 1) % _MICROBATCHES == 0 and not inject
        )
    assert int(state.accumulation.microsteps_in_window) == 0
    return params, state


def _round_trip_training(path, student, bundle, prepared, state):
    """Bind the optimizer checkpoint to the exact visible model on disk."""
    weights = path / "student.eqx"
    # Frozen base scales depend on the weights after warmup.
    eqx.tree_serialise_leaves(weights, prepared)
    model_id = hashlib.sha256(weights.read_bytes()).hexdigest()
    limits = axft.ArrayCheckpointLimits(
        max_manifest_bytes=2_000_000,
        max_arrays=512,
        max_shards=2048,
        max_array_bytes=1_000_000,
        max_total_bytes=10_000_000,
    )
    checkpoint = path / "training.axarr"
    axft.save_array_state_checkpoint(
        checkpoint,
        axft.make_step_state_checkpoint(bundle, state, model_checkpoint_id=model_id),
        limits=limits,
    )
    loaded = eqx.tree_deserialise_leaves(weights, _prepare(student))
    plan = mxft.prepare_finetune(loaded, trainable=_FULL)
    bundle = _optimizer(plan, project=True)
    template = axft.init_finetune_step_state(bundle, plan.trainable)
    restored = axft.load_array_state_checkpoint(
        checkpoint,
        bundle,
        model_checkpoint_id=hashlib.sha256(weights.read_bytes()).hexdigest(),
        applied_updates=_FREEZE - 1,
        template=axft.make_step_state_checkpoint(
            bundle, template, model_checkpoint_id=model_id
        ),
        limits=limits,
    )
    return plan, bundle, axft.step_state_from_checkpoint(restored)


def _transition(student, batches):
    """Warm up for one update, then refit and migrate at a clean boundary."""
    floating = mxft.prepare_finetune(student, trainable=_FULL)
    warm = _optimizer(floating)
    params, state = _train(
        floating,
        _step(warm),
        batches[:_MICROBATCHES],
        floating.trainable,
        axft.init_finetune_step_state(warm, floating.trainable),
    )
    plan = mxft.prepare_finetune(_prepare(floating.combine(params)), trainable=_FULL)
    bundle, slots, report = axft.transfer_optimizer_state(
        old_plan=floating,
        old_bundle=warm,
        old_state=state.optimizer_state,
        new_plan=plan,
        new_bundle=_optimizer(plan, project=True),
        counter_policy="continue_global_step",
    )
    print(
        "preserved",
        report.preserved_ids,
        "reset",
        report.reset_ids,
        "new",
        report.new_ids,
    )
    start = axft.init_finetune_step_state(
        bundle,
        plan.trainable,
        optimizer_state=slots,
        counters=state.counters,
        rng=state.rng,
        loss_scale=state.loss_scale,
    )
    return plan, bundle, start


def _reload(path, model, template, inputs):
    save_model(path, model, {"in_features": 16, "out_features": 3})
    loaded = load_weights(template, path=path)
    np.testing.assert_array_equal(_predict(loaded, inputs), _predict(model, inputs))
    return loaded


def _replay(path, student, batches, rejected, inputs):
    plan, bundle, state = _transition(student, batches)
    step = _step(bundle)
    boundary = (_FREEZE - 1) * _MICROBATCHES
    params, state = _train(
        plan, step, batches[_MICROBATCHES:boundary], plan.trainable, state
    )
    prepared = plan.combine(params)
    restored_plan, restored_bundle, restored_state = _round_trip_training(
        path, student, bundle, prepared, state
    )
    assert eqx.tree_equal(prepared, restored_plan.combine())
    assert eqx.tree_equal(state, restored_state)

    def finish(plan, step, before, state, output):
        params, state = _train(plan, step, rejected, before, state, overflow=True)
        assert eqx.tree_equal(params, before)
        assert int(state.counters.successful_update) == _FREEZE - 1
        assert float(state.loss_scale.loss_scale) == 4.0
        end = boundary + _MICROBATCHES
        active, state = _train(plan, step, batches[boundary:end], params, state)
        params, state = _train(plan, step, batches[end:], active, state)
        assert int(state.counters.successful_update) == _UPDATES
        assert eqx.tree_equal(active.weight.quantizer, params.weight.quantizer)
        hard = lignax.convert(plan.combine(params))
        return _reload(output, hard, student, inputs), state

    trained, state = finish(plan, step, params, state, path / "delayed")
    resumed, resumed_state = finish(
        restored_plan,
        _step(restored_bundle),
        restored_plan.trainable,
        restored_state,
        path / "resumed",
    )
    assert eqx.tree_equal(state, resumed_state)
    np.testing.assert_array_equal(_predict(trained, inputs), _predict(resumed, inputs))
    return resumed


def compare(path: Path, seed: int = 0):
    """Save each candidate and return its reloaded logit error on unseen inputs."""
    teacher_key, data_key, adapter_key = jax.random.split(jax.random.key(seed), 3)
    teacher = eqx.nn.Linear(16, 3, key=teacher_key, dtype=jnp.float32)
    student = jax.tree.map(lambda x: x.astype(jnp.float16), teacher)
    # All four arms train on the same eight batches. Reserve two for an overflow
    # check, then four for scoring. Cache stopped targets outside the optimizer.
    inputs = jax.random.normal(data_key, (14, 4, 16)).astype(jnp.float16)
    start = perf_counter()
    targets = jax.lax.stop_gradient(
        _predict(teacher, inputs.reshape(-1, 16).astype(jnp.float32))
    )
    targets = jax.block_until_ready(targets.reshape(14, 4, 3))
    print(f"teacher {perf_counter() - start:.3f}s including compilation")
    batches = list(zip(inputs[:8], targets[:8], strict=True))
    rejected = list(zip(inputs[8:10], targets[8:10], strict=True))
    heldout, truth = inputs[10:].reshape(-1, 16), targets[10:].reshape(-1, 3)
    qat = _prepare(student)
    ptq = _reload(path / "ptq", lignax.convert(qat), student, heldout)
    fixed = mxq.prepare_fixed_codes(ptq)
    adapter = mxft.apply_lora(
        ptq,
        mxft.LoRAConfig(
            target=mxft.TargetSpec(predicate=mxft.is_linear), rank=2, alpha=4.0
        ),
        key=adapter_key,
    )

    def error(model):
        return float(jnp.mean((_predict(model, heldout) - truth) ** 2))

    scores = {"ptq": error(ptq)}
    for name, model, spec in [
        ("fixed", fixed, mxft.quant_scales_trainable_spec()),
        ("adapter", adapter, _ADAPTERS),
        ("immediate", qat, _FULL),
    ]:
        start = perf_counter()
        plan = mxft.prepare_finetune(model, trainable=spec)
        bundle = _optimizer(plan, project=name == "immediate")
        initial = axft.init_finetune_step_state(bundle, plan.trainable)
        params, state = _train(plan, _step(bundle), batches, plan.trainable, initial)
        assert int(state.counters.successful_update) == _UPDATES
        trained = plan.combine(params)
        if name == "adapter":
            mxft.save_delta(trained, path / name, base_model=ptq, spec=spec)
            loaded = mxft.load_delta(ptq, path / name)
            np.testing.assert_array_equal(
                _predict(loaded, heldout), _predict(trained, heldout)
            )
        else:
            hard = (
                mxq.freeze_codes(trained)
                if name == "fixed"
                else lignax.convert(trained)
            )
            loaded = _reload(path / name, hard, student, heldout)
            if name == "fixed":
                np.testing.assert_array_equal(loaded.weight.values, ptq.weight.values)
        scores[name] = error(loaded)
        print(f"{name} {perf_counter() - start:.3f}s including compilation and reload")
    start = perf_counter()
    scores["delayed"] = error(_replay(path, student, batches, rejected, heldout))
    print(
        f"delayed {perf_counter() - start:.3f}s including compilation and restart control"
    )
    return scores


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        scores = compare(Path(directory))
        print("held-out logit MSE", scores)
        print("lowest error, keeping PTQ on ties", min(scores, key=scores.get))
