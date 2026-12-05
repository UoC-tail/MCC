"""DSRS `check` without its per-node SciPy overhead, for `runtime.py --light`.

The released DSRS code creates a frozen `scipy.stats.beta` object at every quadrature node and integrates with
the frozen `gamma.pdf`. `enable(algo, d)` replaces both by light classes that call the same SciPy kernels with
the same integration bounds (`rv_continuous.expect` of SciPy 1.12) and runs DSRS's one-time precomputation
`calc_fast_beta_th(d)`. The algorithm and its values are unchanged.
"""
import numpy as np
from scipy import integrate
from scipy.stats import beta as _beta_gen, gamma as _gamma_gen


class LightBeta:
    __slots__ = ("a", "b")

    def __init__(self, a, b):
        self.a, self.b = a, b

    def cdf(self, x):
        if x != x:  # NaN, as SciPy's frozen cdf
            return float("nan")
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        return float(_beta_gen._cdf(x, self.a, self.b))


_FROZEN_GAMMA = {}


class LightGamma:
    def __init__(self, a):
        self.a = a
        if a not in _FROZEN_GAMMA:
            _FROZEN_GAMMA[a] = _gamma_gen(a)
        self.frozen = _FROZEN_GAMMA[a]

    def __getattr__(self, name):  # cdf, ppf, ...: the frozen object, created once per shape
        return getattr(self.frozen, name)

    def expect(self, func=None, lb=None, ub=None, conditional=False, **kwds):
        """`rv_continuous.expect` of SciPy 1.12 with the integrand calling `gamma._pdf` directly."""
        a = self.a

        def fun(x, *args):
            if not (0.0 < x < np.inf):
                return func(x) * self.frozen.pdf(x)
            return func(x) * _gamma_gen._pdf(np.float64(x), a)
        if lb is None:
            lb = 0.0
        if ub is None:
            ub = np.inf
        cdf_bounds = _gamma_gen.cdf([lb, ub], a)
        invfac = cdf_bounds[1] - cdf_bounds[0]
        kwds["args"] = ()
        cdf_inner_bounds = cdf_bounds[0] + invfac * np.array([0.05, 1 - 0.05])
        c, d = _gamma_gen._ppf(cdf_inner_bounds, a)
        vals = (integrate.quad(fun, lb, c, **kwds)[0] + integrate.quad(fun, c, d, **kwds)[0]
                + integrate.quad(fun, d, ub, **kwds)[0])
        if conditional:
            vals /= invfac
        return np.array(vals)[()]


def enable(algo, d):
    """Patch the DSRS module `algo` in place (one-time precomputation for dimension `d` included)."""
    algo.calc_fast_beta_th(d)
    algo.Beta, algo.Gamma = LightBeta, LightGamma
