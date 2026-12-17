"""Controlled proxy-versus-fitted ranking on equal-cost projections.

Keep the test role fixed. Every method upgrades eight out of 32 projections
to W8. The exact separable optimum uses held-out errors only as an oracle.
The 16+16 and 32+0 paths share the same 32 training vectors and test rows.
At 32 and 512 fit rows the extra-row diagnostic uses 256 additional samples.
"""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np
from lignax import allocate, presets, ptq

from meristax.quantize._plan import round_to_nearest


@jax.jit
def scores(w, x, rank, val):
    h = jnp.matmul(x.T, x, precision=jax.lax.Precision.HIGHEST) / len(x)
    f = ptq.factor_hessian(h, actorder=True, percdamp=0.01)

    def score(spec):
        r = round_to_nearest(w, spec).dequantize()
        result = ptq.gptq(w, f, spec, return_info=True)
        assert isinstance(result, tuple)
        q, info = result
        q = q.dequantize()
        assert q.shape == w.shape

        def error(rows):
            delta = jnp.matmul(w - q, rows.T, precision=jax.lax.Precision.HIGHEST)
            return jnp.sum(delta**2) / len(rows)

        return jnp.stack(
            [
                allocate.score_hessian_trace(w, r, h),
                allocate.score_hessian_trace(w, q, h),
                error(rank),
                error(val),
            ]
        ), info.fell_back_to_rtn

    a, b = score(presets.w4_per_channel)
    c, d = score(presets.w8_per_channel)
    return a, c, b | d


def run(structured, n, seeds):
    runs = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)

        def normal(*shape, rng=rng):
            return rng.standard_normal(shape, dtype=np.float32)

        rows = []
        for i in range(32):
            w = normal(64, 128)
            z = normal(2560, 128)
            r = (8, 32, 64, 128)[i % 4]
            if structured:
                t = normal(r, 128)
                z = (z[:, :r] @ t) / np.float32(r**0.5) + 0.1 * z
            extra = np.random.default_rng(1000 * seed + i + 100).standard_normal(
                (256, 128), dtype=np.float32
            )
            extras = (
                (extra[:, :r] @ t) / np.float32(r**0.5) + 0.1 * extra
                if structured
                else extra
            )
            ranking = z[16:32] if n == 16 else extras
            a, c, fail = scores(w, z[:n], ranking, z[512:])
            assert not bool(fail)
            rows.append(np.stack([a, c]))
        w4, w8 = np.stack(rows).astype(np.float64).transpose(1, 2, 0)
        gain = w4 - w8
        top = gain.argsort()[:, -8:]
        error = w4[3].sum() - gain[3, top].sum(axis=1)
        ranks = gain.argsort(axis=1).argsort(axis=1)
        overlap = [len(set(j) & set(top[3])) for j in top[:3]]
        runs.append((error, overlap, np.corrcoef(ranks)[:3, 3]))
    error, overlap, rho = (np.stack(col) for col in zip(*runs, strict=True))
    return {
        "structured": structured,
        "fit_rows": n,
        "extra_rows": 16 if n == 16 else 256,
        "error": error.mean(0).tolist(),
        "regret": (error[:, :3] - error[:, 3:]).mean(0).tolist(),
        "top8_overlap": overlap.mean(0).tolist(),
        "spearman": rho.mean(0).tolist(),
        "wins_over_proxy": (error[:, 1:3] < error[:, :1]).sum(0).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Use a positive number of seeds.")
    print(
        "Order: RTN proxy on fit, GPTQ on fit, GPTQ on extra rows, hindsight (error only)"
    )
    for structured, n in ((False, 512), (True, 512), (True, 32), (True, 16)):
        print(json.dumps(run(structured, n, args.seeds)), flush=True)
