"""Train low-precision retrievers against a frozen index on a synthetic single-token task.

The loss combines supervised retrieval with three illustrative distillation terms.
See docs/finetuning/quantized-recovery.md for the controls and their limitations.
"""

from time import perf_counter

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.core.ops import softmax_cross_entropy_with_integer_labels
from meristax.multimodal.models.embeddinggemma2 import truncate_embeddings


def encoder(vocabulary, width, outputs, dtype):
    return eqx.nn.Sequential(
        [
            eqx.nn.Embedding(vocabulary, width, key=jax.random.key(1), dtype=dtype),
            eqx.nn.Linear(width, outputs, key=jax.random.key(2), dtype=dtype),
        ]
    )


def lookup_adapter(model, rank, nf4, *, table=None):
    """Keep sub-byte tables packed and adapt only the frozen projection."""
    base = packed = model
    if nf4 is not None:
        quant = lignax.QuantPlan(
            rules=(
                lignax.Rule(
                    pattern="layers.0.weight", spec=nf4 if table is None else table
                ),
                lignax.Rule(pattern="layers.1.weight", spec=nf4),
            )
        )
        base = lignax.convert(lignax.prepare(model, quant))
        packed = eqx.tree_at(
            lambda m: m.layers[0], base, lignax.pack_tree(base.layers[0])
        )
    adapter = mxft.apply_lora(
        packed,
        mxft.LoRAConfig(
            target=mxft.TargetSpec(predicate=mxft.is_linear), rank=rank, alpha=4.0
        ),
        key=jax.random.key(3),
    )
    spec = mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False)
    return base, packed, spec, mxft.prepare_finetune(adapter, trainable=spec)


def features(rows, valid, dim):
    # Mask padding before normalization, including in its backward pass.
    values = jnp.where(valid[:, None], rows, 0).astype(jnp.float32)
    return truncate_embeddings(values, dim, allowed_dims=(dim,))


def _similarity(queries, documents):
    return jnp.matmul(queries, documents.T, precision="highest")


def _mean(values, valid):
    return jnp.sum(values, where=valid) / jnp.maximum(valid.sum(), 1)


def distillation_terms(student, teacher, documents, query_valid, document_valid):
    """Compare normalized queries and their similarities to frozen targets."""
    teacher = jax.lax.stop_gradient(teacher)
    documents = jax.lax.stop_gradient(documents)
    pairs = query_valid[:, None] & query_valid[None, :]
    pairs &= ~jnp.eye(len(student), dtype=bool)
    # Include every valid in-batch negative, even if it matches no query.
    cross = query_valid[:, None] & document_valid[None, :]
    relation_error = _similarity(student, student) - _similarity(teacher, teacher)
    index_error = _similarity(student - teacher, documents)
    coordinates = jax.vmap(
        lambda s, t: mxft.feature_distillation_loss(s, t, normalize_features=False)
    )(student, teacher)
    return (
        _mean(coordinates, query_valid),
        _mean(relation_error**2, pairs),
        _mean(index_error**2, cross),
    )


@eqx.filter_jit
def _encode(model, ids, valid):
    rows = mxq.call_resolved(model, lambda m: jax.vmap(m)(ids), checkpoint=True)
    return features(rows, valid, 8)


def _loss(model, state, key, ids, valid, positive, targets):
    del key
    rows = _encode(model, ids, valid)
    n = len(positive)
    q_valid, d_valid = valid[:n], valid[n:]
    logits = _similarity(rows[:n], rows[n:]) / 0.2
    logits = jnp.where(d_valid[None, :], logits, -jnp.inf)
    loss = _mean(softmax_cross_entropy_with_integer_labels(logits, positive), q_valid)
    if targets is not None:
        loss += sum(
            distillation_terms(rows[:n], targets[:n], targets[n:], q_valid, d_valid)
        )
    return loss, state


def ndcg_at_10(queries, documents, positive):
    """One relevant document per query, breaking ties in index order."""
    _, order = jax.lax.top_k(_similarity(queries, documents), min(10, len(documents)))
    hits = order == positive[:, None]
    discounts = 1 / jnp.log2(2 + jnp.arange(order.shape[1]))
    return (hits * discounts).sum(axis=1).mean()


def compare():
    """Compare a supervised baseline and live or cached teacher features."""
    try:
        import auxinax as ax
        import auxinax.finetune as axft
    except ModuleNotFoundError as exc:
        if exc.name != "auxinax":
            raise
        raise ImportError("Install auxinax>=3 alongside meristax and lignax.") from exc

    teacher = encoder(32, 16, 12, jnp.float32)
    student = jax.tree.map(lambda x: x.astype(jnp.bfloat16), teacher)
    steps = 4
    # Fit groups to these tiny matrices so that both adapter moments are encoded.
    moments = axft.StateQuantizationConfig(
        enabled=True, codec=ax.CompandedCodec(group_size=4, min_size=1)
    )

    # Each query ID is its positive's column. Both sets end in one padded row.
    positive = jnp.array([0, 5, 3, 5, 7, 0])
    document_ids = jnp.append(jnp.arange(8), 0)
    ids = jnp.concatenate((positive, document_ids))
    valid = jnp.concatenate(
        [jnp.arange(len(x)) < len(x) - 1 for x in (positive, document_ids)]
    )
    ids, valid = jax.block_until_ready((ids, valid))
    start = perf_counter()
    cached = _encode(teacher, ids, valid).block_until_ready()
    cache_seconds = perf_counter() - start
    print(f"Teacher cache {cached.nbytes} B, first encoding {cache_seconds:.6f} s")

    # Held-out IDs double as single-token queries and their own relevant documents.
    docs = jnp.arange(8, 32)
    keep = jnp.ones_like(docs, bool)
    reference = _encode(teacher, docs, keep)
    labels = jnp.arange(len(docs))

    def scores(rows):
        return {
            "frozen_ndcg10": float(ndcg_at_10(rows, reference, labels)),
            "rebuilt_ndcg10": float(ndcg_at_10(rows, rows, labels)),
            "coordinate_mse": float(jnp.mean((rows - reference) ** 2)),
        }

    def train(mode, plan, optimizer, step):
        params = plan.trainable
        state = jax.block_until_ready(axft.init_finetune_step_state(optimizer, params))
        targets = cached if mode == "cached" else None
        teacher_time = 0.0
        times = []
        for _ in range(steps):
            if mode == "live":
                start = perf_counter()
                targets = _encode(teacher, ids, valid).block_until_ready()
                teacher_time += perf_counter() - start
            start = perf_counter()
            params, state, info = jax.block_until_ready(
                step(params, state, plan.frozen, ids, valid, positive, targets)
            )
            times.append(perf_counter() - start)
            assert bool(info.update_applied)
        print(
            f"{mode} teacher {teacher_time:.6f} s, first step {times[0]:.6f} s, "
            f"mean later step {sum(times[1:]) / (steps - 1):.6f} s"
        )
        return _encode(plan.combine(params), docs, keep).block_until_ready()

    control = distillation_terms(-reference, reference, reference, keep, keep)
    print(
        "Rotation losses (coordinates, relations, frozen index)",
        tuple(map(float, control)),
    )
    results = {"teacher": scores(reference), "rotated": scores(-reference)}
    nf4 = lignax.presets.make_nf4(16)
    for name, projection, table in (
        ("bf16", None, None),
        ("int8_nf4", nf4, lignax.presets.w8_per_channel),
        ("int4_nf4", nf4, lignax.presets.w4_per_channel),
        ("nf4", nf4, nf4),
    ):
        _, base, _, plan = lookup_adapter(student, 2, projection, table=table)
        optimizer = axft.adamw_from_plan(
            plan,
            total_steps=steps,
            schedule="constant",
            base_lr=1e-2,
            state_quantization=moments,
        )
        step = eqx.filter_jit(axft.make_finetune_update_step(_loss, optimizer))
        print(f"{name} frozen payload {lignax.tree_nbytes(base, packed=None)} B")
        initial = _encode(base, docs, keep)
        replay = train("cached", plan, optimizer, step)
        if name == "nf4":
            results["ptq"] = scores(initial)
            results["student"] = scores(train("student", plan, optimizer, step))
            live = train("live", plan, optimizer, step)
            assert jnp.allclose(live, replay, rtol=1e-5, atol=1e-6)
            results["live"] = scores(live)
            results["cached"] = scores(replay)
        else:
            results[name] = scores(initial)
            results[f"{name}_cached"] = scores(replay)
    return results


if __name__ == "__main__":
    for mode, scores in compare().items():
        print(mode, scores)
