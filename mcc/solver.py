"""Certified MCC / DSRS bounds via the two-dimensional reduction (paper, Sec. 3 and Alg. 1).

For Gaussian smoothing and a shift r * e_1, the worst case only depends on u = <z, e_1> and w = ||z_{2:d}||_2.
Measure 0 is the reference N(r e_1, s_ref^2 I) of the objective, measures j >= 1 are the sampling
distributions N(0, s_j^2 I) of the constraints. Lower problem:

    min_{g: (u, w) -> [0, 1]}  E_0[g]   s.t.  E_j[g] >= m_j,  Var_j[g] <= v_j.

Alg. 1:  1. a discretised SOCP on a grid gives the multipliers (alpha_j, beta_j);
         2. they define a point of the continuous dual, so its value is a valid bound (weak duality);
         3. this value is bounded from below cell by cell (exact cell probabilities, enclosures of the
            likelihood ratios, tail bounds, adaptive refinement, margins for float round-off).
The result is never below the closed-form NP / VC bounds.
"""
import os
from collections import OrderedDict

import cvxpy as cp
import numpy as np
from scipy import optimize, special

TAIL = 1e-13  # grids cover the [TAIL, 1 - TAIL] quantile range of every measure
PROB_ERR = 1e-12  # bound on the absolute error of one computed 1-D interval probability
LOG_MARGIN = 1e-9  # relative widening of the log-likelihood-ratio enclosures
EPS = np.finfo(np.float64).eps

DISC_U, DISC_W = 100, 25  # discretised SOCP: cells along u, cells per measure along w
FINE_U, FINE_W = 2000, 16  # fine grid on which the multipliers are polished
EVAL_U, EVAL_W = 200, 8  # initial evaluation cells (refined adaptively)
EVAL_TOL = 1e-5  # stop refining when the total quadrature slack is below this
EVAL_MAX_ITER = 60
EVAL_MAX_CELLS = 3_000_000
_CACHE_SIZE = 16


class Laws:
    """Reference (j = 0) and sampling measures (j >= 1) in canonical coordinates."""

    def __init__(self, s_ref, sigmas, r, d):
        self.mu = np.array([r] + [0.0] * len(sigmas), dtype=np.float64)
        self.s = np.array([s_ref] + list(sigmas), dtype=np.float64)
        self.k = d - 1  # chi degrees of freedom of w
        self.n = len(self.s)
        z = -special.ndtri(TAIL)
        self.u_lim = (float(np.min(self.mu - z * self.s)), float(np.max(self.mu + z * self.s)))
        self.w_lo = [self._chi_ppf(j, TAIL) for j in range(self.n)]
        self.w_hi = [self._chi_ppf(j, 1 - TAIL) for j in range(self.n)]
        self.w_med = [self._chi_ppf(j, 0.5) for j in range(self.n)]
        # magnitude of the terms entering the log-ratios (for the round-off margin)
        w_max, u_max = max(self.w_hi), max(abs(self.u_lim[0]), abs(self.u_lim[1]))
        self.log_scale = (self.k * np.max(np.abs(np.log(self.s))) + (w_max ** 2 + (u_max + abs(r)) ** 2)
                          / np.min(self.s) ** 2)

    def _chi_ppf(self, j, q):
        return float(self.s[j] * np.sqrt(2 * special.gammaincinv(self.k / 2, q)))

    def pu(self, j, a, b):
        """P_j(u in [a, b]) (difference on the side of the median for accuracy)."""
        za, zb = (a - self.mu[j]) / self.s[j], (b - self.mu[j]) / self.s[j]
        return np.where(za + zb < 0, special.ndtr(zb) - special.ndtr(za), special.ndtr(-za) - special.ndtr(-zb))

    def pw(self, j, a, b):
        """P_j(w in [a, b]), w / s_j ~ chi_k, via the regularized incomplete gamma function."""
        h = self.k / 2
        a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
        xa, xb = 0.5 * (a / self.s[j]) ** 2, 0.5 * (b / self.s[j]) ** 2
        low = 0.5 * (a + b) < self.w_med[j]
        out = np.empty(a.shape)
        out[low] = special.gammainc(h, xb[low]) - special.gammainc(h, xa[low])
        out[~low] = special.gammaincc(h, xa[~low]) - special.gammaincc(h, xb[~low])
        return out

    def tail_prob(self, j, u_lim, w_lim):
        """Upper bound on P_j((u, w) outside u_lim x w_lim)."""
        pu = special.ndtr((u_lim[0] - self.mu[j]) / self.s[j]) + special.ndtr(-(u_lim[1] - self.mu[j]) / self.s[j])
        h = self.k / 2
        pw = special.gammainc(h, 0.5 * (w_lim[0] / self.s[j]) ** 2) + special.gammaincc(h, 0.5 * (w_lim[1] / self.s[j]) ** 2)
        return float(pu + pw + 4 * PROB_ERR)

    def log_density(self, j, u, w):
        """log p_j(u, w) up to a constant shared by all measures."""
        return -0.5 * ((u - self.mu[j]) / self.s[j]) ** 2 - (self.k + 1) * np.log(self.s[j]) - 0.5 * (w / self.s[j]) ** 2

    def log_ratio_range(self, m, q, ua, ub, wa, wb):
        """Enclosure [lo, hi] of log(p_m / p_q) on the cells [ua, ub] x [wa, wb], and the widths of its
        u- and w-parts (to choose the split direction). The u-part is quadratic, the w-part monotone."""
        mu_m, s_m, mu_q, s_q = self.mu[m], self.s[m], self.mu[q], self.s[q]

        def gu(x):
            return -0.5 * ((x - mu_m) / s_m) ** 2 + 0.5 * ((x - mu_q) / s_q) ** 2

        A = 1 / s_q ** 2 - 1 / s_m ** 2
        B = mu_m / s_m ** 2 - mu_q / s_q ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            vert = np.where(A != 0, -B / A, np.nan)
        inside = (vert > ua) & (vert < ub)
        ga, gb, gv = gu(ua), gu(ub), gu(np.where(inside, vert, ua))
        u_lo = np.minimum(np.minimum(ga, gb), np.where(inside, gv, np.inf))
        u_hi = np.maximum(np.maximum(ga, gb), np.where(inside, gv, -np.inf))
        const = (self.k + 1) * np.log(s_q / s_m)
        wa_, wb_ = -0.5 * wa ** 2 * (1 / s_m ** 2 - 1 / s_q ** 2), -0.5 * wb ** 2 * (1 / s_m ** 2 - 1 / s_q ** 2)
        lo = u_lo + np.minimum(wa_, wb_) + const
        hi = u_hi + np.maximum(wa_, wb_) + const
        margin = LOG_MARGIN * (1 + np.abs(lo) + np.abs(hi)) + 64 * EPS * self.log_scale
        same = m == q
        return (np.where(same, 0.0, lo - margin), np.where(same, 0.0, hi + margin),
                np.where(same, 0.0, u_hi - u_lo), np.where(same, 0.0, np.abs(wb_ - wa_)))


# --- Step 1: discretised SOCP (multipliers only) ---
def _grid_edges(laws, n_u, n_w):
    ue = np.linspace(*laws.u_lim, n_u + 1)
    we = np.unique(np.concatenate([np.linspace(laws.w_lo[j], laws.w_hi[j], n_w + 1) for j in range(laws.n)]))
    return ue, we


def _build_discrete(laws, has_mean, has_var):
    ue, we = _grid_edges(laws, DISC_U, DISC_W)
    P = [np.outer(laws.pu(j, ue[:-1], ue[1:]), laws.pw(j, we[:-1], we[1:])).ravel() for j in range(laws.n)]
    keep = np.logical_or.reduce([p > 1e-15 for p in P])
    P = [p[keep] for p in P]
    g = cp.Variable(int(keep.sum()))
    cons, mean_c, var_c, params = [], {}, {}, {}
    for j in range(1, laws.n):
        if has_mean[j - 1]:
            params[("m", j)] = cp.Parameter()
            cons.append(P[j] @ g >= params[("m", j)])
            mean_c[j] = cons[-1]
        if has_var[j - 1]:
            t = cp.Variable()
            params[("v", j)] = cp.Parameter(nonneg=True)
            cons.append(cp.sum(cp.multiply(P[j], cp.square(g - t))) <= params[("v", j)])
            var_c[j] = (cons[-1], t)
    cons += [g >= 0, g <= 1]
    return {"problem": cp.Problem(cp.Minimize(P[0] @ g), cons), "params": params, "mean": mean_c, "var": var_c}


_PROBLEMS = OrderedDict()


def _get_discrete(s_ref, sigmas, r, d, has_mean, has_var):
    key = (float(s_ref), tuple(float(s) for s in sigmas), float(r), int(d), tuple(has_mean), tuple(has_var))
    if key not in _PROBLEMS:
        _PROBLEMS[key] = _build_discrete(Laws(s_ref, sigmas, r, d), has_mean, has_var)
        if len(_PROBLEMS) > _CACHE_SIZE:
            _PROBLEMS.popitem(last=False)
    _PROBLEMS.move_to_end(key)
    return _PROBLEMS[key]


def _solve(problem):
    """Default CVXPY solver (MOSEK if installed), CLARABEL as fallback. Returns True if solved.

    Inaccurate solutions are fine: the dual bound is valid for any multipliers.
    MCC_MOSEK_THREADS limits MOSEK's thread pool.
    """
    threads = os.environ.get("MCC_MOSEK_THREADS")
    kwargs = {}
    if threads and cp.MOSEK in cp.installed_solvers():
        kwargs = {"solver": cp.MOSEK, "mosek_params": {"MSK_IPAR_NUM_THREADS": int(threads)}}
    for solver in (None, cp.CLARABEL):
        try:
            value = problem.solve(warm_start=False, **kwargs) if solver is None else problem.solve(solver=solver)
        except cp.error.SolverError:
            continue
        if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and value is not None and np.isfinite(value):
            return True
    return False


def discrete_multipliers(m, v, s_ref, sigmas, r, d):
    """Solve the discretised lower problem; returns (primal value, alpha, beta, t) or None on failure."""
    has_mean = [x is not None for x in m]
    has_var = [x is not None for x in v]
    st = _get_discrete(s_ref, sigmas, r, d, has_mean, has_var)
    for (kind, j), p in st["params"].items():
        p.value = float(m[j - 1]) if kind == "m" else float(max(v[j - 1], 0.0))
    if not _solve(st["problem"]):
        return None
    alpha = {j: max(float(c.dual_value), 0.0) for j, c in st["mean"].items()}
    beta = {j: max(float(c.dual_value), 0.0) for j, (c, _) in st["var"].items()}
    t = {j: float(np.clip(tv.value, 0.0, 1.0)) for j, (_, tv) in st["var"].items()}
    return float(st["problem"].value), alpha, beta, t


_FINE = OrderedDict()


def _fine_grid(s_ref, sigmas, r, d):
    """Cell probabilities [n, cells] of all measures on a fine tensor grid (cached)."""
    key = (float(s_ref), tuple(float(s) for s in sigmas), float(r), int(d))
    if key not in _FINE:
        laws = Laws(s_ref, sigmas, r, d)
        ue, we = _grid_edges(laws, FINE_U, FINE_W)
        P = np.stack([np.outer(laws.pu(j, ue[:-1], ue[1:]), laws.pw(j, we[:-1], we[1:])).ravel()
                      for j in range(laws.n)])
        _FINE[key] = P[:, (P > 1e-18).any(axis=0)]
        if len(_FINE) > _CACHE_SIZE:
            _FINE.popitem(last=False)
    _FINE.move_to_end(key)
    return _FINE[key]


def polish_multipliers(m, v, alpha, beta, t, P, max_iter=60):
    """Improve (alpha, beta) >= 0 by maximising the (concave) Lagrangian dual on the fine grid P.

    The result is only a dual point for the certified evaluation, so an inexact optimum is harmless.
    """
    n = P.shape[0]
    mi = [j for j in range(1, n) if m[j - 1] is not None]
    vi = [j for j in range(1, n) if v[j - 1] is not None]
    mass = P.sum(axis=1)
    state = {"t": np.array([t.get(j, 0.5) for j in range(n)])}

    def inner(al, be):
        tt = state["t"].copy()
        a = be[1:] @ P[1:]
        for _ in range(30 if be.any() else 1):
            b = P[0] - (al[1:] + 2 * be[1:] * tt[1:]) @ P[1:]
            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.where(a > 0, np.clip(-b / (2 * a), 0, 1), (b < 0).astype(np.float64))
            if not be.any():
                break
            new = np.concatenate([[0.0], (P[1:] @ g) / mass[1:]])
            done = np.max(np.abs(new - tt)) < 1e-12
            tt = new
            if done:
                break
        state["t"] = tt
        return g, tt

    def negdual(x):
        al, be = np.zeros(n), np.zeros(n)
        al[mi], be[vi] = x[:len(mi)], x[len(mi):]
        g, tt = inner(al, be)
        Eg = P[1:] @ g
        val = P[0] @ g - al[1:] @ (Eg - np.array([m[j - 1] if m[j - 1] is not None else 0.0 for j in range(1, n)]))
        var_terms = np.array([P[j] @ (g - tt[j]) ** 2 - (v[j - 1] if v[j - 1] is not None else 0.0) for j in range(1, n)])
        val += be[1:] @ var_terms
        grad = np.concatenate([[m[j - 1] - Eg[j - 1] for j in mi], [var_terms[j - 1] for j in vi]])
        return -val, -grad

    x0 = np.array([alpha.get(j, 0.0) for j in mi] + [beta.get(j, 0.0) for j in vi])
    try:
        res = optimize.minimize(negdual, x0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(x0),
                                options={"maxiter": max_iter})
        x = res.x if res.fun <= negdual(x0)[0] else x0
    except (ValueError, FloatingPointError):
        x = x0
    negdual(x)  # sets the centres for x
    al = {j: float(x[k]) for k, j in enumerate(mi)}
    be = {j: float(x[len(mi) + k]) for k, j in enumerate(vi)}
    return al, be, {j: float(np.clip(state["t"][j], 0, 1)) for j in vi}


# --- Steps 2-3: certified evaluation of the continuous dual ---
class _Cells:
    """Rectangles [ua, ub] x [wa, wb] with cached 1-D probabilities pu[j], pw[j] of every measure."""

    def __init__(self, laws, ua, ub, wa, wb, pu=None, pw=None):
        self.ua, self.ub, self.wa, self.wb = ua, ub, wa, wb
        self.pu = np.stack([laws.pu(j, ua, ub) for j in range(laws.n)]) if pu is None else pu
        self.pw = np.stack([laws.pw(j, wa, wb) for j in range(laws.n)]) if pw is None else pw

    def __len__(self):
        return len(self.ua)

    def take(self, laws, sel):
        return _Cells(laws, self.ua[sel], self.ub[sel], self.wa[sel], self.wb[sel], self.pu[:, sel], self.pw[:, sel])

    def split(self, laws, along_u):
        """Halve every cell along u (along_u) or w; only the split coordinate is recomputed."""
        cu, cw = self.take(laws, along_u), self.take(laws, ~along_u)
        um, wm = 0.5 * (cu.ua + cu.ub), 0.5 * (cw.wa + cw.wb)
        a = _Cells(laws, np.concatenate([cu.ua, um]), np.concatenate([um, cu.ub]),
                   np.concatenate([cu.wa, cu.wa]), np.concatenate([cu.wb, cu.wb]),
                   pw=np.concatenate([cu.pw, cu.pw], axis=1))
        b = _Cells(laws, np.concatenate([cw.ua, cw.ua]), np.concatenate([cw.ub, cw.ub]),
                   np.concatenate([cw.wa, wm]), np.concatenate([wm, cw.wb]),
                   pu=np.concatenate([cw.pu, cw.pu], axis=1))
        return _Cells.concat(a, b)

    @staticmethod
    def concat(a, b):
        out = object.__new__(_Cells)
        for k in ("ua", "ub", "wa", "wb"):
            setattr(out, k, np.concatenate([getattr(a, k), getattr(b, k)]))
        out.pu = np.concatenate([a.pu, b.pu], axis=1)
        out.pw = np.concatenate([a.pw, b.pw], axis=1)
        return out


def _evaluate_cells(laws, cells, al, be, M, fp_iter=3):
    """Cell-wise optimal response G, centres M_j = E_j[G], and a certified lower bound of int_C min(0, rho)."""
    n, C = laws.n, len(cells)
    P = cells.pu * cells.pw  # [n, C]
    Perr = PROB_ERR * (cells.pu + cells.pw) + PROB_ERR ** 2
    a = (be[1:, None] * P[1:]).sum(0)
    G = np.zeros(C)
    for _ in range(fp_iter if be.any() else 1):
        b = P[0] - ((al[1:] + 2 * be[1:] * M[1:])[:, None] * P[1:]).sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            G = np.where(a > 0, np.clip(-b / (2 * a), 0, 1), (b < 0).astype(np.float64))
        if be.any():
            M = np.concatenate([[0.0], P[1:] @ G])
    coef = np.empty((n, C))  # rho = sum_j coef_j p_j
    coef[0] = 1.0
    coef[1:] = -(al[1:, None] - 2 * be[1:, None] * (G[None, :] - M[1:, None]))
    integral = (coef * P).sum(0)
    integral_err = (np.abs(coef) * Perr).sum(0) + 8 * EPS * (np.abs(coef) * P).sum(0)
    # Enclosures [r_lo, r_hi] of rho / p_q for every base measure q; each gives a valid bound, the best
    # one is kept per cell.
    lb = np.full(C, -np.inf)
    along_u = np.ones(C, dtype=bool)
    lower_neg = (np.minimum(coef, 0.0) * (P + Perr)).sum(0)  # min(0, rho) >= sum_{coef < 0} coef_j p_j
    for q in range(n):
        r_lo, r_hi, mag = np.zeros(C), np.zeros(C), np.zeros(C)
        width_u, width_w = np.zeros(C), np.zeros(C)
        for j in range(n):
            lo, hi, du, dw = laws.log_ratio_range(j, q, cells.ua, cells.ub, cells.wa, cells.wb)
            with np.errstate(over="ignore"):
                e_lo = np.exp(np.minimum(lo, 700.0))
                e_hi = np.where(hi > 700.0, np.inf, np.exp(np.minimum(hi, 700.0)))
            c = coef[j]
            with np.errstate(invalid="ignore"):
                r_lo += np.where(c >= 0, c * e_lo, c * e_hi)
                r_hi += np.where(c >= 0, c * e_hi, c * e_lo)
                mag += np.abs(c) * e_hi
                width_u = np.maximum(width_u, np.abs(c) * e_hi * du)
                width_w = np.maximum(width_w, np.abs(c) * e_hi * dw)
        with np.errstate(invalid="ignore"):
            r_lo -= 16 * EPS * mag
            r_hi += 16 * EPS * mag
            Pq = P[q] + Perr[q]
            cand = np.stack([
                integral - integral_err - np.maximum(r_hi, 0.0) * Pq,  # int rho - int rho^+
                np.minimum(r_lo, 0.0) * Pq,  # rho >= r_lo p_q
                lower_neg,
            ])
        mixed = np.max(np.nan_to_num(cand, nan=-np.inf), axis=0)
        lb_q = np.where(r_hi <= 0, integral - integral_err, np.where(r_lo >= 0, 0.0, mixed))
        better = lb_q > lb
        lb = np.where(better, lb_q, lb)
        along_u = np.where(better, ~(np.nan_to_num(width_w, nan=np.inf) > np.nan_to_num(width_u, nan=np.inf)),
                           along_u)
    slack = np.maximum(np.minimum(integral, 0.0) - lb, 0.0)
    return {"P": P, "Perr": Perr, "G": G, "M": M, "lb": lb, "slack": slack, "along_u": along_u}


def certified_lower_dual(m, v, alpha, beta, t, laws):
    """Certified lower bound of the lower problem for one dual point (alpha_j, beta_j >= 0, start centres t_j)."""
    n = laws.n
    al = np.array([0.0] + [alpha.get(j, 0.0) if m[j - 1] is not None else 0.0 for j in range(1, n)])
    be = np.array([0.0] + [beta.get(j, 0.0) if v[j - 1] is not None else 0.0 for j in range(1, n)])
    M = np.array([0.0] + [t.get(j, 0.5) for j in range(1, n)])
    ue, we = _grid_edges(laws, EVAL_U, EVAL_W)
    UA, WA = np.meshgrid(ue[:-1], we[:-1], indexing="ij")
    UB, WB = np.meshgrid(ue[1:], we[1:], indexing="ij")
    cells = _Cells(laws, UA.ravel(), UB.ravel(), WA.ravel(), WB.ravel())
    u_lim, w_lim = (ue[0], ue[-1]), (we[0], we[-1])
    for it in range(EVAL_MAX_ITER):
        ev = _evaluate_cells(laws, cells, al, be, M)
        M = ev["M"]
        total = ev["slack"].sum()
        if total < EVAL_TOL or it == EVAL_MAX_ITER - 1 or len(cells) > EVAL_MAX_CELLS:
            break
        # refine the cells carrying 90% of the slack
        order = np.argsort(-ev["slack"])
        k = int(np.searchsorted(np.cumsum(ev["slack"][order]), 0.9 * total)) + 1
        sel = np.zeros(len(cells), dtype=bool)
        sel[order[:k]] = True
        cells = _Cells.concat(cells.take(laws, ~sel), cells.take(laws, sel).split(laws, ev["along_u"][sel]))

    P, Perr, G, M = ev["P"], ev["Perr"], ev["G"], ev["M"]
    lin = sum(al[j] * m[j - 1] for j in range(1, n) if m[j - 1] is not None)
    soc = centring = tail_term = 0.0
    for j in range(1, n):
        tail = laws.tail_prob(j, u_lim, w_lim)
        if be[j] > 0:
            # ||y_j||^2 = 4 beta_j^2 E_j[(G - M_j)^2]; G = 0 outside the grid
            V = float((P[j] + Perr[j]) @ (G - M[j]) ** 2) + tail * M[j] ** 2
            V += 8 * EPS * len(G) * V
            soc += 2 * be[j] * np.sqrt(v[j - 1]) * np.sqrt(V)
            # |<y_j, sqrt(p_j)>| = 2 beta_j |E_j[G] - M_j|, M_j = computed sum
            centring += 2 * be[j] * (float(Perr[j] @ G) + 8 * EPS * len(G) * float(P[j] @ G))
        # outside the grid G = 0, rho = p_0 - sum_j (alpha_j + 2 beta_j M_j) p_j
        tail_term -= max(al[j] + 2 * be[j] * M[j], 0.0) * tail
    lb = ev["lb"]
    integ = float(lb.sum()) - 8 * EPS * len(lb) * float(np.abs(lb).sum())
    value = lin - soc - centring + integ + tail_term
    value -= 64 * EPS * (abs(lin) + soc + abs(integ) + abs(tail_term))
    return value, {"cells": len(cells), "slack": float(ev["slack"].sum())}


def relaxation_lower(m, v, s_ref, r):
    """NP / VC bounds from the constraints of the reference noise level alone (valid relaxations)."""
    if m[0] is None:
        return 0.0
    best = float(special.ndtr(special.ndtri(m[0]) - r / s_ref))
    if v[0] is not None:
        best = max(best, m[0] - float(np.sqrt(np.expm1((r / s_ref) ** 2) * v[0])))
    return best - 8 * EPS


def certified_bound(m, v, s_ref, sigmas, r, d, lower=True):
    """Certified bound on the smoothed output E_{N(x + delta, s_ref^2 I)}[f], ||delta||_2 = r, f: R^d -> [0, 1].

    m: bounds on the means E_{N(x, sigmas[j]^2 I)}[f] (lower bounds if `lower`, else upper bounds).
    v: upper bounds on the variances, or None per entry to drop the constraint (all None: DSRS).
    sigmas[0] must equal s_ref. Returns (bound, info): a lower (or, with lower=False, upper) bound.
    """
    assert sigmas[0] == s_ref
    if not lower:  # max E[g] = 1 - min E[1 - g]
        mm = [None if x is None else 1.0 - x for x in m]
        lb, info = certified_bound(mm, v, s_ref, sigmas, r, d, lower=True)
        return 1.0 - lb, info
    m = [None if x is None else float(np.clip(x, 0.0, 1.0)) for x in m]
    v = [None if x is None else float(max(x, 0.0)) for x in v]
    relax = relaxation_lower(m, v, s_ref, r)
    info = {"primal": np.nan, "relaxation": relax, "dual": np.nan, "status": "relaxation"}
    if all(x is None or x <= 0 for x in m):
        return max(relax, 0.0), info
    laws = Laws(s_ref, sigmas, r, d)
    try:
        sol = discrete_multipliers(m, v, s_ref, sigmas, r, d)
    except Exception:  # numerical failure in CVXPY: fall back to the relaxation
        sol = None
    if sol is None:
        info["status"] = "solver_failed"
        return max(relax, 0.0), info
    info["primal"], alpha, beta, t = sol
    if all(x is None for x in v):
        # Mean constraints only (DSRS): the coarse-grid multipliers can be off by ~1e-3; polishing is cheap.
        alpha, beta, t = polish_multipliers(m, v, alpha, beta, t, _fine_grid(s_ref, sigmas, r, d))
    dual, ev = certified_lower_dual(m, v, alpha, beta, t, laws)
    info.update(dual=dual, status="dual" if dual >= relax else "relaxation", **ev)
    return max(dual, relax, 0.0), info

