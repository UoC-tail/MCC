"""Closed-form baseline certificates for Gaussian smoothing N(0, sigma^2 I), vectorised over the radius r.

NP: mean only (Neyman-Pearson; Cohen et al., 2019).  VC: mean + variance (Schuchardt et al., 2023).
The CDF certificate (Kumar et al., 2020) is `confidence.DKWBand`.
"""
import numpy as np
from scipy.stats import norm


def np_bound(mean, r, sigma, side="lower"):
    """Phi(Phi^{-1}(mean) -/+ r / sigma)."""
    shift = -np.asarray(r) / sigma if side == "lower" else np.asarray(r) / sigma
    return norm.cdf(norm.ppf(mean) + shift)


def vc_bound(mean, var, r, sigma, side="lower"):
    """mean -/+ sqrt((exp(r^2 / sigma^2) - 1) * var)."""
    rho = np.exp((np.asarray(r) / sigma) ** 2)
    radius = np.sqrt(np.clip((rho - 1.0) * var, 0.0, None))
    return mean - radius if side == "lower" else mean + radius
