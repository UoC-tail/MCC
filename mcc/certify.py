"""Certification of one image: Monte Carlo scores -> NP, VC, CDF, DSRS and MCC bounds at every radius.

Input: softmax scores of all classes for noisy copies of the image under two noise levels sigma_1, sigma_2.
Setting k smooths with sigma_k (reference noise level); DSRS / MCC add the constraints of the other level.

Protocol of one setting, the same for every certificate (paper, Sec. 4 and App. C):
  * The first N_SELECT reference samples select the top class and are used for nothing else.
  * The confidence bounds of the top class fail with probability <= ALPHA, and so do those of each other
    class (Prop. C.1). ALPHA is split equally among the bounds a certificate uses:
    NP 1 mean, VC mean + variance, CDF 1 band, DSRS 2 means, MCC 2 means + 2 variances.
  * NP / VC / CDF only use reference samples; extra ones give them as many model evaluations as DSRS / MCC.
  * Output columns: "<M><k>" lower bound of the top class, "<M><k>_up" upper bound on every other class,
    both at distance r. Lower bounds are rounded down, upper bounds up.
  * `ball_certified` turns the bounds at the grid radii into a certificate for the whole ball.
"""
import json
from functools import lru_cache

import numpy as np
from scipy.stats import norm

from .baselines import np_bound, vc_bound
from .confidence import DKWBand, bernstein_mean_bound, variance_upper_bound
from .solver import certified_bound

METHODS = ["NP", "VC", "CDF", "DSRS", "MCC"]
ALPHA = 0.01  # eta in the paper: failure probability per class; a prediction holds with probability >= 1 - 2 ALPHA
N_SELECT = 100  # reference samples reserved for selecting the top class
DECIMALS = 4  # directed rounding of the reported bounds
RELAX_MARGIN = 1e-12


def result_columns(full_upper=False):
    cols = ["r"] + [f"{m}{k}{s}" for m in METHODS for k in (1, 2) for s in ("", "_up")]
    return cols + ([f"{m}{k}_up_full" for m in METHODS for k in (1, 2)] if full_upper else [])


def select_classes(scores):
    """Classes in descending order of their mean score on the selection samples."""
    return np.argsort(-np.asarray(scores[:N_SELECT], dtype=np.float64).mean(axis=0), kind="stable")


def _mean_bounds(x, alpha):
    """Lower bound for the top class (column 0), upper bounds for all other classes."""
    return np.append(bernstein_mean_bound(x[:, 0], alpha, "lower"), bernstein_mean_bound(x[:, 1:], alpha, "upper"))


def _var_bounds(x, alpha):
    v = np.append(variance_upper_bound(x[:, 0], alpha), variance_upper_bound(x[:, 1:], alpha))
    return np.minimum(v, 0.25)  # Var[X] <= 1/4 for X in [0, 1]


def _max_upper(lb_top, ub_runner, relax, bound_fn, params=None, envelope=None):
    """Upper bound on all non-top classes at one radius, with as few solves as needed for the decision.

    ub_runner: upper bound of the runner-up; relax[i]: closed-form upper bound of remaining class i (never
    below its certified bound); bound_fn(i): certified bound of class i; envelope(p): one bound for all
    classes whose constraint parameters are <= p (the optimum is monotone in the parameters).
    """
    U = ub_runner
    cand = [i for i in np.argsort(-relax, kind="stable") if relax[i] > U - RELAX_MARGIN]
    while cand:
        if not lb_top > U:  # not certified at this radius: any valid upper bound will do
            return max(U, relax[cand[0]])
        if envelope is not None and len(cand) > 1:
            ub_env = envelope(params[cand].max(axis=0))
            if ub_env < lb_top:  # bounds every class in cand and keeps the decision
                return max(U, ub_env)
        i = cand.pop(0)
        U = max(U, bound_fn(i))
        cand = [c for c in cand if relax[c] > U - RELAX_MARGIN]
    return U


def _max_upper_full(ub_runner, relax, bound_fn, params=None, envelope=None):
    """As `_max_upper`, but without stopping early at radii that are not certified."""
    U = ub_runner
    cand = [i for i in np.argsort(-relax, kind="stable") if relax[i] > U - RELAX_MARGIN]
    while cand:
        i = cand.pop(0)
        U = max(U, bound_fn(i))
        cand = [c for c in cand if relax[c] > U - RELAX_MARGIN]
        if envelope is not None and len(cand) > 1 and envelope(params[cand].max(axis=0)) <= U:
            break
    return U


def certify_setting(ref_all, pair_all, s_ref, s_pair, radii, d, ref_extra=None, alpha=ALPHA, full_upper=False):
    """All bounds of one setting: ({"NP": ..., "NP_up": ..., ...} with one value per radius, top class).

    ref_all / pair_all: scores [n, classes] under the reference / the other noise level.
    ref_extra: extra reference samples for NP / VC / CDF.
    full_upper: also return "<M>_up_full", the upper bound over all other classes computed in full at
    every radius ("<M>_up" is only some valid upper bound at radii that are not certified).
    """
    rank = select_classes(ref_all)
    ref = np.asarray(ref_all[N_SELECT:], dtype=np.float64)
    single = ref if ref_extra is None else np.concatenate([ref, np.asarray(ref_extra, dtype=np.float64)])
    ref, single = ref[:, rank], single[:, rank]  # columns: top class, runner-up, remaining classes
    pair = np.asarray(pair_all[N_SELECT:], dtype=np.float64)[:, rank]
    radii = np.asarray(radii, dtype=np.float64)
    out = {}

    # NP and VC: closed forms for every class.
    m = _mean_bounds(single, alpha)
    out["NP"] = np_bound(m[0], radii, s_ref, "lower")
    out["NP_up"] = np_bound(m[1:, None], radii[None, :], s_ref, "upper").max(axis=0)
    m, v = _mean_bounds(single, alpha / 2), _var_bounds(single, alpha / 2)
    out["VC"] = vc_bound(m[0], v[0], radii, s_ref, "lower")
    out["VC_up"] = vc_bound(m[1:, None], v[1:, None], radii[None, :], s_ref, "upper").max(axis=0)
    out["NP_up_full"], out["VC_up_full"] = out["NP_up"], out["VC_up"]

    # CDF: one DKW band per class. Relaxation (Jensen): NP bound of the mean bound implied by the band.
    bands = [DKWBand(single[:, c], alpha) for c in range(single.shape[1])]
    band_mean = np.array([b.shifted_mean_bound(s_ref, 0.0, "upper") for b in bands[2:]])
    relax = np_bound(band_mean[:, None], radii[None, :], s_ref, "upper")
    lo, up, full = (np.full(len(radii), np.nan) for _ in range(3))
    for j, r in enumerate(radii):
        lo[j] = bands[0].shifted_mean_bound(s_ref, r, "lower")
        ub_runner = bands[1].shifted_mean_bound(s_ref, r, "upper")
        rest = lru_cache(maxsize=None)(lambda i: bands[2 + i].shifted_mean_bound(s_ref, r, "upper"))
        up[j] = _max_upper(lo[j], ub_runner, relax[:, j], rest)
        if full_upper:
            full[j] = _max_upper_full(ub_runner, relax[:, j], rest)
    out["CDF"], out["CDF_up"], out["CDF_up_full"] = lo, up, full

    # DSRS (two means) and MCC (two means, two variances): certified bounds of Alg. 1.
    for name, n_bounds in (("DSRS", 2), ("MCC", 4)):
        params = [_mean_bounds(ref, alpha / n_bounds), _mean_bounds(pair, alpha / n_bounds)]
        if name == "MCC":
            params += [_var_bounds(ref, alpha / n_bounds), _var_bounds(pair, alpha / n_bounds)]
        params = np.stack(params, axis=1)  # one row of constraint parameters per class

        def bound(p, r, lower):
            v = [p[2], p[3]] if name == "MCC" else [None, None]
            return certified_bound([p[0], p[1]], v, s_ref, [s_ref, s_pair], r, d, lower=lower)[0]

        relax = np_bound(params[2:, 0, None], radii[None, :], s_ref, "upper")
        if name == "MCC":
            relax = np.minimum(relax, vc_bound(params[2:, 0, None], params[2:, 2, None], radii[None, :], s_ref, "upper"))
        lo, up, full = (np.full(len(radii), np.nan) for _ in range(3))
        for j, r in enumerate(map(float, radii)):
            lo[j] = bound(params[0], r, True)
            ub_runner = bound(params[1], r, False)
            rest = lru_cache(maxsize=None)(lambda i: bound(params[2 + i], r, False))
            envelope = lambda p: bound(p, r, False)  # noqa: E731
            up[j] = _max_upper(lo[j], ub_runner, relax[:, j], rest, params[2:], envelope)
            if full_upper:
                full[j] = _max_upper_full(ub_runner, relax[:, j], rest, params[2:], envelope)
        out[name], out[name + "_up"], out[name + "_up_full"] = lo, up, full
    return out, int(rank[0])


def _round(x, down):
    """Directed rounding to DECIMALS digits: the result is <= x (down) or >= x (up)."""
    x = np.asarray(x, dtype=np.float64)
    scale = 10.0 ** DECIMALS
    y = (np.floor((x - 1e-12) * scale) if down else np.ceil((x + 1e-12) * scale)) / scale
    while True:  # guard against representation error of y
        bad = (y > x) if down else (y < x)
        if not np.any(bad & np.isfinite(y)):
            return y
        y = np.where(bad, np.nextafter(y, -np.inf if down else np.inf), y)


def assemble(g1, g2, radii, columns):
    """Bounds of setting 1 / 2 (dicts) -> array [len(radii), len(columns)] with directed rounding."""
    res = np.empty((len(radii), len(columns)))
    res[:, 0] = radii
    for i, col in enumerate(columns[1:], start=1):
        head, _, suffix = col.partition("_")  # e.g. "MCC2", "up"
        val = (g1 if head[-1] == "1" else g2)[head[:-1] + ("_" + suffix if suffix else "")]
        res[:, i] = np.minimum(_round(val, down=False), 1.0) if suffix else np.maximum(_round(val, down=True), 0.0)
    return res


def certify_image(entry1, entry2, sigma1, sigma2, radii, d, extra1=None, extra2=None, pair1=None, pair2=None,
                  alpha=ALPHA, full_upper=False):
    """Bounds of one image in both settings: (array [len(radii), columns], top class of setting 1, of setting 2).

    entry1 / entry2: samples under sigma1 / sigma2, dicts with "scores" [n, classes] (see sampling/common.py).
    extra1 / extra2: extra samples under sigma1 / sigma2 for NP / VC / CDF.
    pair1 / pair2: samples of the other noise level for setting 1 / 2 (default: entry2 / entry1). Needed if
    the base classifier depends on the setting (diffusion classifier: denoising step of the reference level).
    """
    pair1, pair2 = entry2 if pair1 is None else pair1, entry1 if pair2 is None else pair2
    x1, x2 = (None if e is None else e["scores"] for e in (extra1, extra2))
    g1, top1 = certify_setting(entry1["scores"], pair1["scores"], sigma1, sigma2, radii, d, x1, alpha, full_upper)
    g2, top2 = certify_setting(entry2["scores"], pair2["scores"], sigma2, sigma1, radii, d, x2, alpha, full_upper)
    return assemble(g1, g2, radii, result_columns(full_upper)), top1, top2


def _grid_step(radii):
    radii = np.asarray(radii, dtype=np.float64)
    step = float(np.max(np.diff(radii))) if len(radii) > 1 else 0.0
    if radii[0] > step / 2:  # the points closer to x than radii[0] - step / 2 would not be covered
        raise ValueError("the radius grid must start at 0 (or within half a step of it)")
    return step


def ball_certified(lower, upper, radii, sigma):
    """Certified on the whole ball ||delta|| <= radii[k] (arrays [..., len(radii)]).

    lower / upper: bounds on the sphere of each grid radius. sigma * Phi^{-1}(smoothed score) is 1-Lipschitz
    (Salman et al., 2019) and every point of the ball is within step / 2 of a grid sphere, so it suffices that
    Phi^{-1}(lower_j) - Phi^{-1}(upper_j) > step / sigma for all grid radii j <= k.
    """
    step = _grid_step(radii)
    with np.errstate(invalid="ignore"):
        gap = norm.ppf(np.asarray(lower, dtype=np.float64)) - norm.ppf(np.asarray(upper, dtype=np.float64))
    return np.logical_and.accumulate(gap > (step + 1e-9) / sigma + 1e-9, axis=-1)


def ball_bounds(lower, upper, radii, sigma):
    """Lower / upper bounds for every point of the ball ||delta|| <= radii[k], by the argument of `ball_certified`."""
    shift = _grid_step(radii) / (2 * sigma)
    lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    return (np.minimum.accumulate(norm.cdf(norm.ppf(lower) - shift), axis=-1),
            np.maximum.accumulate(norm.cdf(norm.ppf(upper) + shift), axis=-1))


def certified_correct(res, method, setting):
    """[images, radii]: correctly classified and certified on the whole ball, from a result file of scripts/certify.py."""
    cols = list(res["columns"])
    sigma = json.loads(str(res["config"]))["sigma" + setting]
    lower = res["bounds"][:, :, cols.index(f"{method}{setting}")]
    upper = res["bounds"][:, :, cols.index(f"{method}{setting}_up")]
    correct = np.asarray(res["pred" + setting]) == np.asarray(res["labels"])
    return ball_certified(lower, upper, res["radii"], sigma) & correct[:, None]
