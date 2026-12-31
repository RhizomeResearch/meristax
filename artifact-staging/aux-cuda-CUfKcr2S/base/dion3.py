"""Measure a compiled Dion3 update with fractional selection and Newton–Schulz backends."""

import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

import auxinax as ax

_CASES = {
    "standard-dense": (False, False),
    "standard-symmetric": (False, True),
    "gram-dense": (True, False),
    "gram-symmetric": (True, True),
}


def run(rows, columns, fraction, dtype, repeats, case=None):
    rng = np.random.default_rng(42)
    p, g = (
        jnp.asarray(rng.standard_normal((rows, columns), dtype=np.float32))
        for _ in range(2)
    )
    for name, (gram, kernels) in _CASES.items():
        if case is not None and name != case:
            continue
        tx = ax.dion3(
            fraction=fraction,
            use_gram_newton_schulz=gram,
            use_symmetric_kernels=kernels,
            polar_dtype=dtype,
        )
        state = tx.init(p)
        exe = jax.jit(tx.update).lower(g, state, p).compile()
        for _ in range(5):
            jax.block_until_ready(exe(g, state, p))
        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            jax.block_until_ready(exe(g, state, p))
            timings.append(1000 * (time.perf_counter() - start))
        hlo = exe.as_text() or ""
        print(
            json.dumps(
                {
                    "rows": rows,
                    "columns": columns,
                    "fraction": fraction,
                    "polar_dtype": dtype,
                    "gram": gram,
                    "symmetric": kernels,
                    "symmetric_calls": sum(
                        "dion_symmetric_gemm" in line and "custom-call(" in line
                        for line in hlo.splitlines()
                    ),
                    "median_ms": statistics.median(timings),
                    "xla_temp_bytes": exe.memory_analysis().temp_size_in_bytes,
                    "peak_device_bytes": (jax.devices()[0].memory_stats() or {}).get(
                        "peak_bytes_in_use"
                    )
                    if case
                    else None,
                    "state_bytes": sum(x.nbytes for x in jax.tree.leaves(state)),
                    "device": jax.devices()[0].device_kind,
                    "jax": jax.__version__,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--columns", type=int, default=2048)
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument(
        "--polar-dtype", choices=("float32", "float16"), default="float32"
    )
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument(
        "--case",
        choices=_CASES,
        help="Run one backend in a fresh process to measure its peak device allocation.",
    )
    args = parser.parse_args()
    run(
        args.rows,
        args.columns,
        args.fraction,
        args.polar_dtype,
        args.repeats,
        args.case,
    )
