"""Plan paired comparisons and stress-test selection on synthetic independent units.

Run `python benchmarks/paired_quality.py --trials 5000 --scipy`. Add `--groups`
for overlapping required and monitoring slices. The fixed menu gets the same
total sample budget as screening plus confirmation. They are counterfactual
designs on simulated data. Never choose between them using a real holdout.

The four candidates have increasing costs. On each unit they share one baseline
correctness outcome. With probability 0.6 they share one uniform variate for
disagreement with that baseline, otherwise they draw independently. Multinomial
sampling of the resulting joint table keeps memory independent of sample size.

Boundary trials use the least favorable noninferiority null, drop = margin.
Unsafe trials exceed it by 0.0005. In the mixed population the cheapest
candidate violates the margin. With --groups the second candidate loses a
further 0.02 on the monitoring slice. Its overlap with the required slice
can also break that claim. Joint power is the unconditional probability of
qualifying a truly good artifact. Regret charges fallback for any unsafe
choice or abstention, relative to the cheapest truly good artifact.

References
    Tango (1998) https://pubmed.ncbi.nlm.nih.gov/9595618/
    PropCIs https://github.com/cran/PropCIs/blob/master/R/scoreci.mp.R
    SciPy https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
"""

import argparse
import json
import math
import subprocess
from functools import lru_cache
from itertools import product
from statistics import NormalDist

import numpy as np

from meristax.quantize._paired import paired_score, tango_limits

_NORMAL = NormalDist()
_COST = np.array([1.0, 1.1, 1.5, 2.0, 4.0])  # Last entry is the float fallback.
_FLIPS = np.array(list(product([0, 1], repeat=4)))
_CASES = [
    (26, 33, 512),
    (33, 26, 512),
    (1, 0, 512),
    (0, 1, 512),
    (0, 0, 512),
    (512, 0, 512),
    (0, 512, 512),
    (2, 5, 7),
]


def plan(args):
    """Normal approximation for a single prespecified candidate."""
    gap = args.margin - args.drop
    variance = args.discordance - args.drop**2
    z_power = _NORMAL.inv_cdf(args.power)

    def required(z, power):
        return math.ceil((z + _NORMAL.inv_cdf(power)) ** 2 * variance / gap**2)

    def gate(n, z):
        se = math.sqrt(variance / n)
        need = required(z, args.power)
        return {
            "units": n,
            "half_width": z * se,
            "detectable_gap": (z + z_power) * se,
            "units_for_power": need,
            "shortfall": max(0, need - n),
            "pass_probability": _NORMAL.cdf(gap / se - z),
        }

    z = -_NORMAL.inv_cdf(args.alpha)
    screen = gate(args.dev, args.kappa)
    confirm = gate(args.holdout, z)
    return {
        "screen": screen,
        "confirmation": confirm,
        "joint_probability": screen["pass_probability"] * confirm["pass_probability"],
        "units_for_joint_power_equal_stage_power": {
            "screen": required(args.kappa, math.sqrt(args.power)),
            "confirmation": required(z, math.sqrt(args.power)),
        },
        "fixed_menu": gate(args.dev + args.holdout, -_NORMAL.inv_cdf(args.alpha / 4)),
        "zero_drop_units_for_half_width": math.ceil(
            z**2 * args.discordance / args.margin**2
        ),
        "conservative_units_for_power": math.ceil(
            (z + z_power) ** 2 * args.discordance / gap**2
        ),
    }


def _population(args, scenario):
    # Rows identify aggregate, required and monitoring membership. The
    # latter two overlap on 4% of units, with marginal shares 20% and 8%.
    mass = np.array([0.76, 0.16, 0.04, 0.04]) if args.groups else np.ones(1)
    slices = (
        np.array([[1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 1, 1]])
        if args.groups
        else np.ones((1, 1), int)
    )
    tau = np.array([0.20, args.discordance, 0.06, 0.02])
    drops = np.full((len(mass), 4), args.margin)
    if scenario == "unsafe":
        drops += 0.0005
    elif scenario == "mixed":
        drops[:] = [args.margin + 0.0005, args.drop, args.drop / 2, 0]
        if args.groups:
            drops[2:, 1] += 0.02
    # Remove roundoff at equality so the null includes its exact boundary.
    truth = (slices * mass) @ drops / (slices @ mass)[:, None]
    if scenario == "boundary":
        truth.fill(args.margin)
    ref = np.array([0.2, 0.8])  # Incorrect, correct
    p = (tau + drops[:, None, :] * np.array([-1, 1])[:, None]) / (2 * ref[:, None])
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Infeasible conditional flip probabilities for this scenario.")
    p = p[:, :, None, :]
    independent = np.where(_FLIPS, p, 1 - p).prod(axis=-1)
    high = np.where(_FLIPS, p, 1).min(axis=-1)
    low = np.where(_FLIPS, 0, p).max(axis=-1)
    coupled = np.maximum(0, high - low)
    probabilities = (
        (0.6 * coupled + 0.4 * independent) * ref[None, :, None] * mass[:, None, None]
    )
    np.testing.assert_allclose(probabilities.sum(), 1)
    np.testing.assert_allclose(
        (probabilities[:, 1] - probabilities[:, 0]) @ _FLIPS,
        mass[:, None] * drops,
        atol=1e-14,
    )
    return probabilities, slices, truth


def _counts(rng, n, trials, probabilities, slices):
    sampled = rng.multinomial(n, probabilities.ravel(), size=trials)
    cells = sampled.reshape(trials, *probabilities.shape)
    units = cells.sum(axis=(2, 3)) @ slices.T
    gains = slices @ (cells[:, :, 0] @ _FLIPS)
    losses = slices @ (cells[:, :, 1] @ _FLIPS)
    return np.stack(np.broadcast_arrays(units[..., None], gains, losses), axis=-1)


@lru_cache(maxsize=16384)
def _limits(n, gains, losses, z):
    return tango_limits(gains, losses, n, z=z)


def _verdict(counts, args, z, *, screening=False):
    """Apply the aggregate, joint requirement and simultaneous warning rules."""
    passed = True
    for index, row in enumerate(counts):
        n, b, c = map(int, row)
        if index == 2:
            # One monitoring family member. Missing support gives no warning.
            if n and _limits(n, b, c, z)[0] > args.margin:
                return "fail"
        elif screening:
            if n < 2:
                passed = False
            else:
                delta = (c - b) / n
                se = math.sqrt(max(0, (c + b) / n - delta**2) / (n - 1))
                passed &= delta + args.kappa * se <= args.margin
        elif n:
            lo, hi = _limits(n, b, c, z)
            if lo > args.margin:
                return "fail"
            passed &= hi <= args.margin
        else:
            passed = False
    return "pass" if passed else "inconclusive"


def simulate(args, scenario):
    probabilities, slices, truth = _population(args, scenario)
    rng = np.random.default_rng(args.seed)
    dev = _counts(rng, args.dev, args.trials, probabilities, slices)
    final = _counts(rng, args.holdout, args.trials, probabilities, slices)
    safe = np.all(truth[:2] < args.margin, axis=0)
    oracle = _COST[np.flatnonzero(np.append(safe, True))[0]]
    z = -_NORMAL.inv_cdf(args.alpha)

    def run(two_stage):
        chosen = np.full(args.trials, 4)
        inconclusive = screened = 0
        # Both menus can veto any of four candidates on the shared split.
        critical = -_NORMAL.inv_cdf(args.alpha / 4)
        for i in range(args.trials):
            scores = dev[i] if two_stage else dev[i] + final[i]
            outcomes = [
                _verdict(c, args, critical, screening=two_stage)
                for c in scores.transpose(1, 0, 2)
            ]
            if "pass" not in outcomes:
                inconclusive += "inconclusive" in outcomes
                continue
            best = outcomes.index("pass")  # Declared ascending cost
            if two_stage:
                screened += 1
                result = _verdict(final[i, :, best], args, z)
                inconclusive += result == "inconclusive"
                if result != "pass":
                    continue
            chosen[i] = best
        qualified = chosen < 4
        valid = np.append(safe, False)[chosen]
        # Charge float fallback for both no selection and unsafe deployment.
        regret = np.where(valid, _COST[chosen], _COST[-1]) - oracle
        report = {
            "qualified": float(qualified.mean()),
            "false_qualification": float((qualified & ~valid).mean()),
            "joint_power": float(valid.mean()) if np.any(safe) else None,
            "inconclusive": inconclusive / args.trials,
            "failed": (args.trials - int(qualified.sum()) - inconclusive) / args.trials,
            "mean_cost_regret": float(regret.mean()),
            "selections_including_fallback": np.bincount(chosen, minlength=5).tolist(),
        }
        if two_stage:
            report["screened"] = screened / args.trials
            report["confirmation_given_screen"] = (
                int(qualified.sum()) / screened if screened else None
            )
        return report

    # Marginal coverage on development units for each fixed candidate.
    # This diagnostic has no role in selecting or confirming the winner.
    coverage = [
        np.mean([_limits(int(n), int(b), int(c), z)[1] >= d for n, b, c in rows])
        for rows, d in zip(dev[:, 0].transpose(1, 0, 2), truth[0], strict=True)
    ]
    return {
        "population_drops": truth.tolist(),
        "dev_upper_coverage": coverage,
        "oracle_cost": float(oracle),
        "fixed_menu": run(False),
        "two_stage": run(True),
    }


def check_scipy():
    """Independently solve the PropCIs cell equation and resample paired units."""
    import scipy
    from scipy.optimize import brentq
    from scipy.stats import bootstrap

    z = -_NORMAL.inv_cdf(0.05)

    def roots(b, c, n):
        center = (c - b) / n

        def score(delta):
            if delta == center:
                return 0.0
            # Constrained probability of a gain in PropCIs notation, q21.
            a = (2 * n - c + b) * delta - b - c
            q21 = (math.sqrt(a * a + 8 * n * b * delta * (1 - delta)) - a) / (4 * n)
            sd = math.sqrt(n * (2 * q21 + delta * (1 - delta)))
            return (
                (c - b - n * delta) / sd
                if sd
                else math.copysign(math.inf, center - delta)
            )

        lo = -1 if b == n else brentq(lambda x: score(x) - z, -1, center)
        hi = 1 if c == n else brentq(lambda x: score(x) + z, center, 1)
        return lo, hi

    expected = np.array([roots(*case) for case in _CASES])
    actual = np.array([tango_limits(*case, z=z) for case in _CASES])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)
    rng = np.random.default_rng(42)
    ref = rng.normal(size=113)
    new = ref + rng.exponential(size=ref.size) - 1
    score = paired_score(
        ref, new, binary=False, higher_is_better=True, alpha=0.05, seed=7
    )
    result = bootstrap(
        (ref, new),
        lambda x, y, axis: np.mean(x - y, axis=axis),
        paired=True,
        method="percentile",
        confidence_level=0.90,
        n_resamples=10_000,
        batch=128,
        rng=np.random.default_rng(7),
    )
    bounds = np.array([score.lower, score.upper])
    np.testing.assert_allclose(bounds, result.confidence_interval, rtol=0, atol=1e-12)
    return {
        "scipy": scipy.__version__,
        "paired_bootstrap": bounds.tolist(),
        "max_tango_error": float(np.max(np.abs(actual - expected))),
    }


def check_propcis():
    """Run the original R implementation when Rscript and PropCIs are installed."""
    source = """
    cat(as.character(getRversion()), as.character(packageVersion("PropCIs")), "\\n")
    tab <- read.csv(file("stdin"), header=FALSE)
    for (i in seq_len(nrow(tab))) {
        ci <- PropCIs::scoreci.mp(tab[i,1], tab[i,2], tab[i,3], 0.90)$conf.int
        cat(sprintf("%.17g %.17g\\n", ci[1], ci[2]))
    }
    """
    out = subprocess.run(
        ["Rscript", "--vanilla", "-e", source],
        check=True,
        text=True,
        input="".join(f"{b},{c},{n}\n" for b, c, n in _CASES),
        stdout=subprocess.PIPE,
    )
    header, *rows = out.stdout.splitlines()
    r_version, package_version = header.split()
    expected = np.loadtxt(rows)
    actual = np.array(
        [tango_limits(*case, z=-_NORMAL.inv_cdf(0.05)) for case in _CASES]
    )
    # scoreci.mp stops at a step smaller than 1e-7.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-7)
    return {
        "r": r_version,
        "PropCIs": package_version,
        "confidence": 0.90,
        "cases": [
            {"gains": b, "losses": c, "pairs": n, "limits": limits.tolist()}
            for (b, c, n), limits in zip(_CASES, expected, strict=True)
        ],
        "max_tango_error": float(np.max(np.abs(actual - expected))),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dev", type=int, default=512, help="independent screening units"
    )
    parser.add_argument(
        "--holdout", type=int, default=512, help="independent confirmation units"
    )
    parser.add_argument(
        "--trials", type=int, default=1000, help="repetitions per scenario"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--margin", type=float, default=0.005, help="allowable absolute accuracy loss"
    )
    parser.add_argument(
        "--drop",
        type=float,
        default=0.002,
        help="planning alternative and second mixed candidate's base loss",
    )
    parser.add_argument(
        "--discordance",
        type=float,
        default=0.10,
        help="pilot loss plus gain probability for the second candidate",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05, help="one-sided family error target"
    )
    parser.add_argument(
        "--power", type=float, default=0.8, help="target power for sample planning"
    )
    parser.add_argument(
        "--kappa",
        type=float,
        default=1.0,
        help="standard errors added to the observed drop in screening",
    )
    parser.add_argument(
        "--groups",
        action="store_true",
        help="add overlapping primary and monitoring slices",
    )
    parser.add_argument(
        "--scipy",
        action="store_true",
        help="check the paired bootstrap and score roots with SciPy",
    )
    parser.add_argument(
        "--propcis",
        action="store_true",
        help="check score limits with Rscript and the R package PropCIs",
    )
    args = parser.parse_args()
    if not (
        min(args.dev, args.holdout, args.trials) > 0
        and args.seed >= 0
        and 0 < args.alpha < 0.5 < args.power < 1
        and 0 <= args.kappa < math.inf
        and 0 <= args.drop < args.margin < args.discordance <= 1
    ):
        parser.error(
            "Check sample sizes, tails, screening threshold and paired drop assumptions."
        )
    output = {
        "settings": vars(args),
        "normal": plan(args),
        "max_unconditional_rate_se": 0.5 / math.sqrt(args.trials),
    }
    if args.scipy:
        output["scipy_reference"] = check_scipy()
    if args.propcis:
        output["r_reference"] = check_propcis()
    for scenario in ("boundary", "unsafe", "mixed"):
        output[scenario] = simulate(args, scenario)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
