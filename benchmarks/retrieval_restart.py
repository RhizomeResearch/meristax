"""Resume BF16 LoRA on a packed INT4 lookup and frozen NF4 projection.

Run `python -m benchmarks.retrieval_restart` from Meristax with Auxinax installed.
Two fresh interpreters share only a Meristax adapter delta and an Auxinax
checkpoint. Compare a two-to-four device restart with the same mesh change
in memory. Use --platform cuda for four local GPUs or the CPU default. This synthetic task checks replay within one JAX version.
"""

import hashlib
import io
import json
import tempfile
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path


def _run(directory, platform, resume):
    import jax

    jax.config.update("jax_platforms", platform)
    if platform == "cpu":
        jax.config.update("jax_num_cpu_devices", 4)

    import auxinax as ax
    import auxinax.finetune as axft
    import equinox as eqx
    import jax.numpy as jnp
    import lignax
    import numpy as np
    from auxinax.optim.codecs import EncodedStateLeaf
    from examples.finetuning import quantized_retrieval as retrieval
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    import meristax.finetune as mxft
    from meristax._io import sha256_file

    if jax.local_device_count() < 4:
        raise ValueError(f"Expected at least four local {platform} devices.")
    teacher = retrieval.encoder(32, 16, 12, jnp.float32)
    student = jax.tree.map(lambda x: x.astype(jnp.bfloat16), teacher)
    _, base, spec, plan = retrieval.lookup_adapter(
        student, 4, lignax.presets.make_nf4(16), table=lignax.presets.w4_per_channel
    )
    delta, path = directory / "adapter", directory / "training.axarr"
    if resume:
        plan = mxft.prepare_finetune(mxft.load_delta(base, delta), trainable=spec)
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=3,
        base_lr=1e-2,
        schedule="constant",
        state_quantization=axft.StateQuantizationConfig(
            enabled=True, codec=ax.CompandedCodec(group_size=4, min_size=1)
        ),
    )
    step = eqx.filter_jit(axft.make_finetune_update_step(retrieval._loss, bundle))
    positive = jnp.array([2, 0, 3, 2])
    ids = jnp.concatenate((positive, jnp.arange(8), jnp.array([0])))
    valid = jnp.arange(len(ids)) < len(ids) - 1
    batch = ids, valid, positive, retrieval._encode(teacher, ids, valid)

    def place(count):
        mesh = Mesh(np.array(jax.local_devices()[:count]), ("model",))
        params = jax.device_put(plan.trainable, NamedSharding(mesh, P("model", None)))
        frozen = jax.device_put(plan.frozen, NamedSharding(mesh, P()))
        return params, axft.init_finetune_step_state(bundle, params), frozen

    params, state, frozen = place(4 if resume else 2)
    if not resume:
        for _ in range(2):
            params, state, info = step(params, state, frozen, *batch)
            if not info.update_applied:
                raise RuntimeError("The warmup update was rejected.")
        mxft.save_delta(plan.combine(params), delta, base_model=base, spec=spec)

    model_id = sha256_file(delta / "adapter_config.json")
    limits = axft.ArrayCheckpointLimits(
        max_manifest_bytes=2_000_000,
        max_arrays=512,
        max_shards=2048,
        max_array_bytes=1_000_000,
        max_total_bytes=10_000_000,
    )
    checkpoint = axft.make_step_state_checkpoint(
        bundle, state, model_checkpoint_id=model_id
    )
    if resume:
        restored = axft.load_array_state_checkpoint(
            path,
            bundle,
            template=checkpoint,
            model_checkpoint_id=model_id,
            applied_updates=2,
            limits=limits,
        )
        state = axft.step_state_from_checkpoint(restored)
    else:
        axft.save_array_state_checkpoint(path, checkpoint, limits=limits)
        target, template, frozen = place(4)

        # Match the resumed BF16 reduction order without reloading the saved state.
        def move(x, destination):
            layout = destination.sharding if destination.committed else None
            return jax.device_put(x, layout)

        params, state = jax.tree.map(
            move, jax.device_get((params, state)), (target, template)
        )

    leaves = jax.tree.leaves(
        state.optimizer_state, is_leaf=lambda x: isinstance(x, EncodedStateLeaf)
    )
    moments = [x for x in leaves if isinstance(x, EncodedStateLeaf)]
    roles = sorted(x.role for x in moments if x.codec_id == "companded")
    if roles != ["mu", "mu", "nu", "nu"]:
        raise RuntimeError("Expected two encoded moments for each LoRA matrix.")
    for array in jax.tree.leaves((params, moments)):
        if len(array.addressable_shards) != 4 or array.is_fully_replicated:
            raise RuntimeError("Expected four shards of each factor, code and scale.")

    def digest(tree):
        buffer = io.BytesIO()
        eqx.tree_serialise_leaves(buffer, tree)
        return hashlib.sha256(buffer.getbuffer()).hexdigest()

    before = digest((params, state))
    params, state, info = step(params, state, frozen, *batch)
    if not info.update_applied or int(state.counters.successful_update) != 3:
        raise RuntimeError("Expected the third committed update.")
    heldout = jnp.arange(8, 32)
    keep = jnp.ones_like(heldout, bool)
    queries = retrieval._encode(plan.combine(params), heldout, keep)
    index = retrieval._encode(teacher, heldout, keep)
    labels = jnp.arange(len(index))
    return {
        "jax": jax.__version__,
        "device": jax.local_devices()[0].device_kind,
        "restored_sha256": before,
        "adapter_sha256": digest(params),
        "state_sha256": digest(state),
        "queries_sha256": digest(queries),
        "updates": int(state.counters.successful_update),
        "moment_bytes": sum(x.nbytes for x in moments),
        "loss": float(info.value),
        "frozen_ndcg10": float(retrieval.ndcg_at_10(queries, index, labels)),
    }


def _fresh_process(directory, platform, *, resume):
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as worker:
        return worker.submit(_run, Path(directory), platform, resume).result()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        expected = _fresh_process(directory, args.platform, resume=False)
        actual = _fresh_process(directory, args.platform, resume=True)
    if expected != actual:
        raise RuntimeError(f"Uninterrupted {expected} differs from resumed {actual}")
    print(json.dumps(actual, allow_nan=False))


if __name__ == "__main__":
    main()
