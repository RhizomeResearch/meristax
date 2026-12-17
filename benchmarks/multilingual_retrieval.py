"""Evaluate BF16 and quantized EmbeddingGemma 2 text retrieval on Tatoeba.

Run from the Meristax checkout with Auxinax, tokenizers and safetensors.
Use one fresh process and output directory per lookup format. This is a
development split of the public translation pairs with custom scoring.

https://huggingface.co/google/embeddinggemma-2
https://huggingface.co/datasets/mteb/tatoeba-bitext-mining
https://aclanthology.org/Q19-1038/
https://arxiv.org/abs/2610.37364
https://arxiv.org/abs/2210.07316
"""

import gzip
import hashlib
import json
import os
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import auxinax as ax
import auxinax.finetune as axft
import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
from auxinax.optim.codecs import EncodedStateLeaf
from benchmarks.ptq_comparison import normalize
from examples.finetuning.quantized_retrieval import distillation_terms
from models import embeddinggemma2 as eg
from safetensors import safe_open

import meristax
import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax._io import sha256_file
from meristax.core.ops import softmax_cross_entropy_with_integer_labels
from meristax.multimodal.preprocessing import (
    EmbeddingGemma2Input,
    EmbeddingGemma2Tokenizer,
    format_document,
    format_query,
)
from meristax.quantize._compare import _inventory
from meristax.quantize._paired import paired_score
from meristax.serialization import load_weights, save_model

TATOEBA = "4f65d2990c55534b6aa84eeb7da78b1f13c97426"
LANGUAGES = ("ara", "deu", "fra", "hin", "jpn")
TRAIN, TEST, WIDTH, BATCH = 64, 384, 64, 16


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def peak_bytes():
    stats = jax.devices()[0].memory_stats()
    return stats["peak_bytes_in_use"] if stats else None


def load_text_model(path):
    weights = path / eg.UPSTREAM_WEIGHTS_FILE
    eg.verify_upstream(weights, eg.UPSTREAM_WEIGHTS_SHA256)
    template = eqx.filter_eval_shape(
        lambda: eg.EmbeddingGemma2(
            text_config={},
            vision_config=None,
            audio_config=None,
            key=jax.random.key(42),
        )
    )
    with safe_open(str(weights), framework="np") as archive:
        state = {
            k: archive.get_tensor(k)
            for k in sorted(archive.keys())
            if k.startswith("language_model.")
        }
    used = set()
    net = eg._fill_component(
        template, state, eg._text_key_map, used, dtype=jnp.bfloat16
    )
    if used != state.keys():
        raise ValueError(f"Unused text weights {state.keys() - used}")
    return net


def pairs(snapshot, path):
    tok = EmbeddingGemma2Tokenizer(
        path=snapshot / eg.UPSTREAM_TOKENIZER_FILE,
        expected_sha256=eg.UPSTREAM_TOKENIZER_SHA256,
    )
    # A query has one positive in the combined English index. Exclude
    # duplicate texts across languages, roles and the adaptation split.
    seen = set()
    sequences = set()
    data = np.zeros((len(LANGUAGES), TRAIN + TEST, 2, WIDTH), np.int32)
    for lang, rows in zip(LANGUAGES, data, strict=True):
        file = path / f"{lang}-eng.jsonl.gz"
        n = 0
        with gzip.open(file) as inputs:
            for pair in map(json.loads, inputs):
                q, d = (pair[k].strip() for k in ("sentence1", "sentence2"))
                if not q or not d or q == d or q in seen or d in seen:
                    continue
                qids = tok.encode(format_query(q))
                dids = tok.encode(format_document(d))
                if max(len(qids), len(dids)) > WIDTH or 0 in qids or 0 in dids:
                    continue
                if tuple(qids) in sequences or tuple(dids) in sequences:
                    continue
                sequences.update((tuple(qids), tuple(dids)))
                rows[n, 0, : len(qids)] = qids
                rows[n, 1, : len(dids)] = dids
                seen.update((q, d))
                n += 1
                if n == len(rows):
                    break
        if n != len(rows):
            raise ValueError(f"Only {n} usable {lang} pairs.")
        emit(language=lang, source_sha256=sha256_file(file))
    return data[:, :TRAIN].reshape(-1, 2, WIDTH), data[:, TRAIN:].reshape(-1, 2, WIDTH)


def quantize(base, table):
    if table == "bf16":
        return base
    row = (
        lignax.presets.w4_per_channel
        if table == "int4"
        else lignax.presets.w8_per_channel
    )
    body = mxq.weight_plan(base, lignax.presets.make_nf4())
    rows = lignax.Rule(pattern="text_model.token_embedding.weight", spec=row)
    net = lignax.convert(lignax.prepare(base, lignax.QuantPlan((*body.rules, rows))))
    if table == "int4":
        net = eqx.tree_at(
            lambda m: m.text_model.token_embedding,
            net,
            lignax.pack_tree(net.text_model.token_embedding),
        )
    return net


@eqx.filter_jit
def encode(net, x):
    def row(m, ids):
        mask = ids != 0
        tokens = m.features(EmbeddingGemma2Input(ids, mask), inference=True)
        return tuple(
            m.text_model.pool_and_normalize(tokens, mask, truncate_dim=dim).astype(
                jnp.float32
            )
            for dim in m.text_model.mrl_dims
        )

    return mxq.call_resolved(
        net, lambda m: jax.vmap(lambda ids: row(m, ids))(x), checkpoint=True
    )


def loss(m, state, key, ids, features):
    del key
    q, d = jnp.split(encode(m, ids)[-1], 2)
    logits = jnp.matmul(q, d.T, precision="highest") / 0.05
    task = softmax_cross_entropy_with_integer_labels(logits, jnp.arange(len(q)))
    value = task.mean()
    if features is not None:
        refq, refd = jnp.split(features, 2)
        keep = jnp.ones(len(q), bool)
        value += sum(distillation_terms(q, refq, refd, keep, keep))
    return value, state


def adapt(base, train, targets, path):
    m = mxft.apply_lora(
        base,
        mxft.LoRAConfig(
            target=mxft.TargetSpec(include=("text_model.embedding_projection",)),
            rank=8,
            alpha=16.0,
        ),
        key=jax.random.key(42),
    )
    spec = mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False)
    plan = mxft.prepare_finetune(m, trainable=spec, labels=mxft.LLRDConfig(decay=1.0))
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=len(train) // BATCH,
        schedule="constant",
        base_lr=0.001,
        state_quantization=axft.StateQuantizationConfig(
            enabled=True, codec=ax.CompandedCodec()
        ),
    )
    params = plan.trainable
    if {leaf.dtype for leaf in jax.tree.leaves(params)} != {jnp.dtype(jnp.bfloat16)}:
        raise ValueError("Both LoRA factors must be BF16.")
    state = jax.block_until_ready(axft.init_finetune_step_state(bundle, params))
    step = eqx.filter_jit(axft.make_finetune_update_step(loss, bundle))
    times = []
    for order in np.random.default_rng(42).permutation(len(train)).reshape(-1, BATCH):
        ids = np.concatenate(train[order].transpose(1, 0, 2))
        ref = (
            None
            if targets is None
            else np.concatenate(targets[order].transpose(1, 0, 2))
        )
        start = perf_counter()
        params, state, info = jax.block_until_ready(
            step(params, state, plan.frozen, ids, ref)
        )
        times.append(perf_counter() - start)
        if not info.update_applied:
            raise FloatingPointError("Adapter update rejected")
    leaves = jax.tree.leaves(
        state.optimizer_state, is_leaf=lambda x: isinstance(x, EncodedStateLeaf)
    )
    moments = [
        a
        for a in leaves
        if isinstance(a, EncodedStateLeaf) and a.codec_id == "companded"
    ]
    if sorted(x.role for x in moments) != ["mu", "mu", "nu", "nu"]:
        raise ValueError("Both LoRA factors must have compressed moments.")
    model = plan.combine(params)
    mxft.save_delta(model, path, base_model=base, spec=spec)
    restored = mxft.load_delta(base, path)
    np.testing.assert_array_equal(
        encode(restored, ids[:BATCH])[-1], encode(model, ids[:BATCH])[-1]
    )
    emit(
        training=path.name,
        updates=len(times),
        first_step_s=times[0],
        median_step_s=np.median(times[1:]),
        moment_bytes=sum(m.nbytes for m in moments),
        adapter=_inventory(path),
    )
    return restored


def extract(model, pairs, role):
    batches = pairs.reshape(-1, BATCH, WIDTH)
    first = jax.device_put(batches[0])
    jax.block_until_ready((model, first))
    run: Any = encode
    start = perf_counter()
    compiled = run.lower(model, first).compile()
    compilation = perf_counter() - start
    jax.block_until_ready(compiled(model, first))
    times = []
    values = []
    for batch in batches:
        x = jax.device_put(batch).block_until_ready()
        start = perf_counter()
        out = jax.block_until_ready(compiled(model, x))
        times.append(perf_counter() - start)
        values.append(jax.device_get(out))
    usage = compiled.compiled.memory_analysis()
    emit(
        role=role,
        lower_compile_s=compilation,
        p50_ms=1000 * np.median(times),
        p95_ms=1000 * np.percentile(times, 95),
        valid_tokens_per_second=np.count_nonzero(batches) / sum(times),
        argument_bytes=usage.argument_size_in_bytes,
        temporary_bytes=usage.temp_size_in_bytes,
    )
    return tuple(
        np.concatenate(parts).reshape(len(pairs), 2, -1)
        for parts in zip(*values, strict=True)
    )


def gains(q, d):
    # Each query has one positive at its own row. Use document order to break ties.
    scores = q @ d.T
    positive = np.diag(scores)[:, None]
    ahead = np.count_nonzero(scores > positive, axis=1)
    ties = np.tril(scores == positive, k=-1).sum(axis=1)
    rank = ahead + ties
    return np.where(rank < 10, 1 / np.log2(2 + rank), 0.0)


def scores(role, rows, reference, test):
    queries = test[:, 0]
    counts = np.bincount(queries.ravel())
    # A rare query contains a token seen once across all held-out queries.
    rare = np.any(counts[queries] == 1, axis=1)
    for row, ref in zip(rows, reference, strict=True):
        dim = row.shape[-1]
        q = normalize(row[:, 0])
        teacher = normalize(ref[:, 0])
        docs = normalize(ref[:, 1])
        baseline = gains(teacher, docs)
        for kind, index in (("frozen", docs), ("rebuilt", normalize(row[:, 1]))):
            if role == "teacher" and kind == "rebuilt":
                continue
            values = gains(q, index)
            hits = values > 0
            by_lang = values.reshape(len(LANGUAGES), TEST)
            # Descriptive single-comparison bounds conditional on this
            # document set. Only query IDs are evaluation units.
            ndcg = paired_score(
                baseline,
                values,
                binary=False,
                higher_is_better=True,
                alpha=0.05,
                seed=7,
            )
            recall = paired_score(
                baseline > 0,
                hits,
                binary=True,
                higher_is_better=True,
                alpha=0.05,
                seed=7,
            )
            emit(
                role=role,
                index=kind,
                dim=int(dim),
                ndcg10=ndcg.candidate,
                recall10=recall.candidate,
                paired_ndcg10=ndcg.to_dict(),
                paired_recall10=recall.to_dict(),
                delta_percentiles=np.percentile(
                    values - baseline, [1, 5, 50, 95, 99]
                ).tolist(),
                coordinate_mse=float(np.mean((q - teacher) ** 2)),
                rare_count=int(rare.sum()),
                rare_ndcg10=float(values[rare].mean()) if rare.any() else None,
                rare_recall10=float(hits[rare].mean()) if rare.any() else None,
                by_language={
                    lang: {
                        "ndcg10": float(v.mean()),
                        "recall10": float((v > 0).mean()),
                    }
                    for lang, v in zip(LANGUAGES, by_lang, strict=True)
                },
                index_sha256=hashlib.sha256(index.tobytes()).hexdigest(),
            )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--hub", type=Path, default=Path.home() / ".cache/huggingface/hub"
    )
    parser.add_argument("--table", choices=("bf16", "int8", "int4"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    snapshot = (
        args.hub
        / "models--google--embeddinggemma-2"
        / "snapshots"
        / eg.UPSTREAM_REVISION
    )
    path = (
        args.hub
        / "datasets--mteb--tatoeba-bitext-mining"
        / "snapshots"
        / TATOEBA
        / "test"
    )
    train, test = pairs(snapshot, path)
    emit(
        versions={
            "meristax": meristax.__version__,
            "lignax": lignax.__version__,
            "auxinax": ax.__version__,
            "jax": jax.__version__,
            "tokenizers": version("tokenizers"),
            "safetensors": version("safetensors"),
        },
        device=jax.devices()[0].device_kind,
        xla_flags=os.environ.get("XLA_FLAGS", ""),
        table=args.table,
        teacher=eg.UPSTREAM_WEIGHTS_SHA256,
        train=len(train),
        test=len(test),
        token_sha256=hashlib.sha256(train.tobytes() + test.tobytes()).hexdigest(),
    )
    teacher = jax.block_until_ready(load_text_model(snapshot))
    all_pairs = np.concatenate([train, test])
    ref = extract(teacher, all_pairs, "teacher")
    targets = ref[-1][: len(train)]
    index = tuple(r[len(train) :] for r in ref)
    scores("teacher", index, index, test)
    start = perf_counter()
    model = jax.block_until_ready(quantize(teacher, args.table))
    emit(conversion_seconds=perf_counter() - start, peak_after_conversion=peak_bytes())
    start = perf_counter()
    checkpoint = save_model(args.output / "base", model, {})
    save_seconds = perf_counter() - start
    artifact = _inventory(checkpoint)
    start = perf_counter()
    base = jax.block_until_ready(load_weights(teacher, path=checkpoint))
    load_s = perf_counter() - start
    emit(
        checkpoint=artifact,
        save_seconds=save_seconds,
        load_seconds=load_s,
        unpacked_bytes=lignax.tree_nbytes(base, packed=False),
        packed_bytes=lignax.tree_nbytes(base, packed=True),
        resident_bytes=lignax.tree_nbytes(base, packed=None),
    )
    del teacher
    if args.table == "int4" and not base.text_model.token_embedding.weight.packed:
        raise ValueError("Restored table is not packed")
    initial = extract(base, test, "initial")
    before = encode(model, test.reshape(-1, WIDTH)[:BATCH])
    for expected, actual in zip(before, initial, strict=True):
        np.testing.assert_array_equal(
            expected, actual.reshape(-1, actual.shape[-1])[:BATCH]
        )
    if args.table == "bf16":
        for expected, actual in zip(index, initial, strict=True):
            np.testing.assert_array_equal(expected, actual)
    del model
    scores("initial", initial, index, test)
    for mode, cached in (("supervised", None), ("distilled", targets)):
        adapted = adapt(base, train, cached, args.output / mode)
        result = extract(adapted, test, mode)
        scores(mode, result, index, test)
    emit(process_peak_device_bytes=peak_bytes())


if __name__ == "__main__":
    main()
