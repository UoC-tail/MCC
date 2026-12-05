"""Confidence bounds from Monte Carlo samples (paper, App. C).

`x`: i.i.d. scores in [0, 1] along axis 0, in the order in which they were sampled ([n] or [n, K]).
Every bound is one-sided and holds with probability >= 1 - alpha.
"""
import numpy as np
from scipy.stats import norm

ROUND_OFF = 1e-12  # widens every bound to cover floating-point round-off


def bernstein_mean_bound(x, alpha, side="lower"):
    """Empirical Bernstein bound on E[X] (Maurer & Pontil, 2009, Theorem 4), clipped to [0, 1]."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    mean, var = np.mean(x, axis=0), np.var(x, axis=0, ddof=1)
    log_term = np.log(2 / alpha)
    radius = np.sqrt(2 * var * log_term / n) + 7 * log_term / (3 * (n - 1)) + ROUND_OFF
    bound = np.clip(mean - radius if side == "lower" else mean + radius, 0, 1)
    return float(bound) if bound.ndim == 0 else bound


def variance_upper_bound(x, alpha, c1=1 / 2, c2=1 / 2 ** 4, c3=1 / 2 ** 2, c4=1 / 2):
    """Upper confidence bound on Var[X] (Martinez-Taboada & Ramdas, 2025, Corollary 4.3), with the
    predictable plug-in estimates and default constants of their Sec. 4.2."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    t = np.arange(1, n + 1, dtype=np.float64).reshape((n,) + (1,) * (x.ndim - 1))

    def past_sum(y):  # sum_{i < t} y_i
        return np.cumsum(y, axis=0) - y

    mu = (c4 + past_sum(x)) / t
    dev2 = (x - mu) ** 2
    sig2 = (c3 + past_sum(dev2)) / t
    resid2 = (dev2 - sig2) ** 2
    m4 = (c2 + past_sum(resid2)) / t
    log_inv = np.log(1 / alpha)
    lam = np.minimum(np.sqrt(2 * log_inv / (n * m4)), c1)
    psi = -np.log1p(-lam) - lam
    centre = np.sum(lam * dev2, axis=0) / np.sum(lam, axis=0)
    radius = (log_inv + np.sum(psi * resid2, axis=0)) / np.sum(lam, axis=0)
    bound = centre + radius + ROUND_OFF
    return float(bound) if bound.ndim == 0 else bound


class DKWBand:
    """One-sided DKW band of the empirical CDF (CDF certificate of Kumar et al., 2020)."""

    def __init__(self, x, alpha, n_bins=None):
        x = np.asarray(x, dtype=np.float64)
        xs = np.sort(x)
        # Bins are the sample values themselves (the first n_bins of them, if given) plus {0, 1}.
        self.bins = np.unique(np.concatenate([[0.0], x[:n_bins], [1.0]]))
        self.ecdf = np.searchsorted(xs, self.bins, side="right") / float(len(x))  # F_n(b)
        self.ecdf_left = np.searchsorted(xs, self.bins, side="left") / float(len(x))  # F_n(b-)
        self.error = float(np.sqrt(np.log(1 / alpha) / (2 * len(x)))) + ROUND_OFF

    def shifted_mean_bound(self, sigma, radius, side="lower"):
        """Bound on the smoothed mean after an l2 shift of size `radius`: E[X] = int_0^1 (1 - F(t)) dt,
        with the NP bound applied to every level set and F bounded by the band on every bin."""
        width = np.diff(self.bins)
        if side == "lower":
            cdf = np.clip(self.ecdf_left[1:] + self.error, 0, 1)  # upper bound of F on [b_j, b_{j+1})
            cdf = norm.cdf(norm.ppf(cdf) + radius / sigma)
            return float(1.0 - np.sum(cdf * width))
        cdf = np.clip(self.ecdf[:-1] - self.error, 0, 1)  # lower bound of F on [b_j, b_{j+1})
        cdf = norm.cdf(norm.ppf(cdf) - radius / sigma)
        return float(1.0 - np.sum(cdf * width))
