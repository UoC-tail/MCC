"""Certified lower and upper bounds on the output of a smoothed regressor with outputs in [0, 1] (paper, Fig. 3).

Columns as in `mcc.certify`: "<M><k>" lower and "<M><k>_up" upper bound of setting k at distance r. Each bound
holds with probability >= 1 - alpha, split equally among the confidence bounds of the certificate.
With n_two_level = n, DSRS / MCC use the first n samples of each noise level and NP / VC / CDF all samples of
the reference level (paper: 2 x 25,000 vs. 50,000, i.e. the same number of model evaluations).
"""
import numpy as np

from .baselines import np_bound, vc_bound
from .certify import assemble, result_columns
from .confidence import DKWBand, bernstein_mean_bound, variance_upper_bound
from .solver import certified_bound


def certify_regression_setting(ref, pair, s_ref, s_pair, radii, d, alpha=0.01, n_two_level=None):
    """ref / pair: outputs in [0, 1] under the reference / the other noise level. Returns {"NP": ..., "NP_up": ..., ...}."""
    two = (ref, pair) if n_two_level is None else (ref[:n_two_level], pair[:n_two_level])
    band = DKWBand(ref, alpha, n_bins=max(1, len(ref) // 2))
    out = {}
    for side, suf in (("lower", ""), ("upper", "_up")):
        def mean(x, a):
            return bernstein_mean_bound(x, a, side)

        def var(x, a):
            return variance_upper_bound(np.asarray(x, dtype=np.float64), a)

        def solve(m, v):
            return np.array([certified_bound(m, v, s_ref, [s_ref, s_pair], float(r), d, lower=side == "lower")[0]
                             for r in radii])

        out["NP" + suf] = np.clip(np_bound(mean(ref, alpha), radii, s_ref, side), 0, 1)
        out["VC" + suf] = np.clip(vc_bound(mean(ref, alpha / 2), var(ref, alpha / 2), radii, s_ref, side), 0, 1)
        out["CDF" + suf] = np.clip([band.shifted_mean_bound(s_ref, float(r), side) for r in radii], 0, 1)
        out["DSRS" + suf] = solve([mean(x, alpha / 2) for x in two], [None, None])
        out["MCC" + suf] = solve([mean(x, alpha / 4) for x in two], [var(x, alpha / 4) for x in two])
    return out


def certify_regression_image(out1, out2, sigma1, sigma2, radii, d, alpha=0.01, n_two_level=None):
    """Bounds of one image in both settings, array [len(radii), len(result_columns())]."""
    g1 = certify_regression_setting(out1, out2, sigma1, sigma2, radii, d, alpha, n_two_level)
    g2 = certify_regression_setting(out2, out1, sigma2, sigma1, radii, d, alpha, n_two_level)
    return assemble(g1, g2, radii, result_columns())
