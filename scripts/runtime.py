"""Runtime of one double-mean bound: DSRS (Li et al., 2022) vs. our two-dimensional formulation (paper, Sec. 4).

    git clone https://github.com/llylly/DSRS
    OMP_NUM_THREADS=1 MCC_MOSEK_THREADS=1 python scripts/runtime.py --dsrs DSRS [--light]

Both methods get the same two means (d = 3072, sigma = 0.12 / 0.121, r = 0.12; the second mean is chosen such
that its constraint is active). --light runs DSRS without its SciPy object overhead (scripts/dsrs_light.py).
DSRS needs torch and statsmodels.
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mcc.solver  # noqa: E402

D, SIGMA1, SIGMA2, R = 3 * 32 * 32, 0.12, 0.121, 0.12


def second_mean(m1, delta=0.05):
    """Mean under sigma2 of the worst case of the first mean constraint alone, plus delta."""
    return float(norm.cdf(SIGMA1 * norm.ppf(m1) / SIGMA2) + delta)


def run_ours(m1, m2):
    mcc.solver._PROBLEMS.clear()  # caches off: the timing includes all set-up work
    mcc.solver._FINE.clear()
    return mcc.solver.certified_bound([m1, m2], [None, None], SIGMA1, [SIGMA1, SIGMA2], R, D)[0]


def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dsrs", help="path of a clone of https://github.com/llylly/DSRS (default: time our method only)")
    p.add_argument("--light", action="store_true", help="DSRS without its SciPy object overhead")
    p.add_argument("--n", type=int, default=5, help="number of instances")
    args = p.parse_args()

    methods = {"ours": run_ours}
    if args.dsrs:
        sys.path.insert(0, os.path.abspath(args.dsrs))
        from algo import algo
        if args.light:
            import dsrs_light
            dsrs_light.enable(algo, D)

        def run_dsrs(m1, m2):  # the means as exact values (p1L = p1R, q1L = q1R)
            return algo.check(disttype="gaussian", r=R, d=D, k=0, sigma=SIGMA1, beta=SIGMA2, p1L=m1, p1R=m1,
                              q1L=m2, q1R=m2, bisearch_precision=10., bisearch_boundary=500., range_width=32.0,
                              eps=1e-6)
        methods["DSRS"] = run_dsrs

    for fn in methods.values():  # warm-up: imports, solver licence
        fn(0.78, second_mean(0.78))
    times = {name: [] for name in methods}
    for m1 in np.linspace(0.80, 0.89, args.n):
        m2 = second_mean(m1)
        line = f"m1={m1:.4f} m2={m2:.4f}"
        for name, fn in methods.items():
            value, t = timed(fn, m1, m2)
            times[name].append(t)
            line += f"  {name} {value:.6f} ({t:.2f}s)"
        print(line, flush=True)
    print("mean time: " + ", ".join(f"{k} {np.mean(v):.2f}s" for k, v in times.items()))

if __name__ == "__main__":
    main()
