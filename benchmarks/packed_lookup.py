"""Measure real W4 checkpoint conversion, load, resolved lookup and adapter hashing.

Run from the Meristax checkout on Linux with a disk-backed scratch directory.

    python benchmarks/packed_lookup.py --directory ../artifact-staging

Each measurement starts a fresh process. Times include transfers and
synchronization. Host RSS includes mapped files and JAX, and high-water
marks are cumulative within a process. Traced Python/NumPy peaks cover
only allocations visible to tracemalloc during the measured stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path


def _memory(device):
    stats = device.memory_stats() or {}
    host = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        name, _, size = line.partition(":")
        if name in ("VmRSS", "VmHWM"):
            host[name] = int(size.split()[0]) * 1024
    return {
        "host_rss": host["VmRSS"],
        "host_peak": host["VmHWM"],
        "device_live": stats.get("bytes_in_use"),
        "device_peak": stats.get("peak_bytes_in_use"),
        "device_reserved": stats.get("bytes_reserved"),
    }


def _worker(path, vocab, width, stage, packed):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import lignax
    import numpy as np

    import meristax.quantize as mxq
    from meristax.finetune.peft._compat import hash_inexact_pytree
    from meristax.serialization import load_weights, save_model

    class Model(eqx.Module):
        tokens: eqx.nn.Embedding

        def __call__(self, ids):
            return jax.vmap(self.tokens)(ids)

    def wrap(weights):
        return Model(eqx.nn.Embedding(weight=weights))

    # Every row includes both signed endpoints and has an exactly representable scale.
    def generate():
        rows = jnp.arange(vocab, dtype=jnp.int32)[:, None]
        codes = (rows + jnp.arange(width)) % 15 - 7
        return (codes * ((rows % 4 + 1) / 8)).astype(jnp.bfloat16)

    device = jax.devices()[0]
    result = {
        "jax": jax.__version__,
        "device": device.device_kind,
        "shape": [vocab, width],
        "stage": stage,
        "packed": packed,
    }
    template = eqx.filter_eval_shape(
        wrap, jax.ShapeDtypeStruct((vocab, width), jnp.bfloat16)
    )
    result["before"] = _memory(device)
    if stage == "save":
        weights = jax.jit(generate)().block_until_ready()
        plan = lignax.QuantPlan(
            rules=(
                lignax.Rule(
                    pattern="tokens.weight", spec=lignax.presets.w4_per_channel
                ),
            )
        )
        config = mxq.WeightPTQConfig(
            plan, method="rtn", packed_embeddings="rtn" if packed else None
        )
        start = time.perf_counter()
        net, _ = mxq.quantize_ptq(wrap(weights), weights=config)
        jax.block_until_ready(net)
        result["conversion_s"] = time.perf_counter() - start
        result["converted"] = _memory(device)
        start = time.perf_counter()
        save_model(path, net, {})
        result["save_s"] = time.perf_counter() - start
        result["saved"] = _memory(device)
        result["artifact_bytes"] = sum(p.stat().st_size for p in path.iterdir())
        # Header metadata binds the residency policy. Compare the tensor payload.
        with (path / "model.safetensors").open("rb") as file:
            file.seek(8 + int.from_bytes(file.read(8), "little"))
            result["payload_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        return result

    # Load a pre-existing artifact without allocating a dense template.
    tracemalloc.start()
    start = time.perf_counter()
    net = jax.block_until_ready(load_weights(template, path=path, device=device))
    result["load_s"] = time.perf_counter() - start
    result["load_traced_peak"] = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    result["loaded"] = _memory(device)
    table = net.tokens.weight
    if table.packed != packed or table.logical_shape != (vocab, width):
        raise AssertionError("Unexpected table layout after loading")
    result["payload_bytes"] = table.nbytes
    if stage == "digest":
        tracemalloc.start()
        start = time.perf_counter()
        result["digest"] = hash_inexact_pytree(
            net,
            include_head=True,
            include_values=True,
            logical_ids_only=False,
            prefix="",
        )
        result["digest_s"] = time.perf_counter() - start
        result["digest_traced_peak"] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        result["hashed"] = _memory(device)
        return result

    tokens = np.random.default_rng(42).integers(vocab, size=256, dtype=np.int32)
    tokens[:3] = [vocab - 1, 0, vocab - 1]
    ids = jax.device_put(tokens).block_until_ready()

    def lookup(model, indices):
        return mxq.call_resolved(model, lambda resolved: resolved(indices))

    start = time.perf_counter()
    compiled = jax.jit(lookup).lower(net, ids).compile()
    result["compile_s"] = time.perf_counter() - start
    start = time.perf_counter()
    y = compiled(net, ids).block_until_ready()
    result["first_us"] = (time.perf_counter() - start) * 1e6
    elapsed = []
    for _ in range(55):
        start = time.perf_counter()
        compiled(net, ids).block_until_ready()
        elapsed.append((time.perf_counter() - start) * 1e6)
    result["median_us"] = statistics.median(elapsed[5:])
    result["looked_up"] = _memory(device)
    stats = compiled.memory_analysis()
    hlo = compiled.as_text()
    if stats is None or hlo is None:
        raise RuntimeError("The lookup benchmark requires XLA memory and HLO reports.")
    result["argument_bytes"] = stats.argument_size_in_bytes
    result["temporary_bytes"] = stats.temp_size_in_bytes
    result["dense_shape_in_hlo"] = any(
        f"{dtype}[{vocab},{width}]" in hlo for dtype in ("bf16", "f32")
    )
    rows = tokens[:, None]
    expected = ((rows + np.arange(width)) % 15 - 7) * ((rows % 4 + 1) / 8)
    np.testing.assert_array_equal(y, expected)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--vocabulary", type=int, default=262144)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument(
        "--stage", choices=("save", "lookup", "digest"), help=argparse.SUPPRESS
    )
    parser.add_argument("--packed", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.vocabulary < 1 or args.width < 15:
        parser.error("Use a positive vocabulary and at least 15 columns.")
    if args.stage:
        result = _worker(
            args.directory, args.vocabulary, args.width, args.stage, args.packed
        )
        print(json.dumps(result, allow_nan=False))
        return
    with tempfile.TemporaryDirectory(dir=args.directory) as root:
        for stage in ("save", "lookup", "digest"):
            pair = []
            for case in ("packed", "unpacked"):
                cmd = [
                    sys.executable,
                    __file__,
                    "--directory",
                    str(Path(root) / case),
                    "--stage",
                    stage,
                    "--width",
                    str(args.width),
                    "--vocabulary",
                    str(args.vocabulary),
                ]
                if case == "packed":
                    cmd.append("--packed")
                line = subprocess.check_output(cmd, text=True)
                pair.append(json.loads(line))
                print(line.strip(), flush=True)
            for key in ("payload_sha256", "digest"):
                if key in pair[0] and pair[0][key] != pair[1][key]:
                    raise AssertionError(f"Different {key} for equivalent tables")


if __name__ == "__main__":
    main()
