"""QPF pulse design: Stetcu, Baroni, Carlson, PRC 108, L031306 (2023), arXiv:2211.10545, energy stage only,
following the authors' design notebook (A. Baroni, optimize_times_phases.ipynb).

On Hs = (H - E0)/W in [0, 1] with scaled gap g = Delta/W:
  pseudo-spectrum {0} u linspace(g, 1, 999); filter prod_i cos(t_i E + delta_i);
  cost |1 - prod cos(delta_i) / sqrt(sum_E prod_i cos^2(t_i E + delta_i))|,
  sum t_i = T = pi / g, 0 <= t_i <= T/3, SLSQP from halving times;
  v3: phases delta_i with prod cos^2(delta_i) >= 0.9;  v4: no phases.
m (number of pulses) is chosen by lowest design cost over m = 4..12. Pulses are applied shortest first.
No J^2 / symmetry stage here (kept even with QETU, which has none).
"""
import numpy as np
from scipy.optimize import minimize


def design(g, m, method):
    T = np.pi / g
    E = np.r_[0.0, np.linspace(g, 1, 999)]
    split = lambda x: (x[:m], x[m:] if method == "v3" else np.zeros(m))
    cost = lambda x: abs(1 - np.prod(np.cos(split(x)[1])) /
                         np.sqrt(np.sum(np.prod(np.cos(E[:, None] * split(x)[0] + split(x)[1]) ** 2, axis=1))))
    cons = [{"type": "eq", "fun": lambda x: abs(np.sum(x[:m]) - T)}]
    if method == "v3":
        cons.append({"type": "ineq", "fun": lambda x: np.prod(np.cos(x[m:]) ** 2) - 0.9})
    h = 1.0 / 2.0 ** np.arange(m)
    r = minimize(cost, np.r_[T * h / h.sum(), np.zeros(m)], method="SLSQP", constraints=cons,
                 bounds=[(0, T / 3)] * m + [(-np.pi / 2, np.pi / 2)] * m, options=dict(maxiter=5000, ftol=1e-12),
                 tol=1e-13)
    t, d = split(r.x)
    d = np.asarray(d)
    keep = t > 1e-6 * T                                      # SLSQP can leave zero-length pulses: drop them
    t, d = t[keep], d[keep]
    o = np.argsort(t)
    return dict(times=t[o], phases=d[o], m=int(keep.sum()), cost=float(r.fun), f0=float(np.prod(np.cos(d))))


def best_design(g, method, ms=range(4, 13)):
    out = None
    for m in ms:
        q = design(g, m, method)
        if method == "v3" and q["f0"] ** 2 < 0.85:          # SLSQP exit with infeasible phases
            continue
        if out is None or q["cost"] < out["cost"] * (1 - 1e-6):
            out = q
    return out


def filt(times, phases, lam):
    """Designed filter prod_i cos(t_i lam + delta_i) on scaled energies lam."""
    lam = np.asarray(lam, float)[..., None]
    return np.prod(np.cos(lam * np.asarray(times) + np.asarray(phases)), axis=-1)


# ---------- v5: minimax design, no per-pulse cap, total-time knob ----------
# Objective: the worst leaked level max_{E in [g, 1]} prod_i cos^2(t_i E), via a soft-max of log f(E)^2 (log-sum-exp)
# with temperature beta = 2 ... 2048, analytic gradients, multistart SLSQP (halving, equal and 22 random splits),
# m = 4..12 chosen by the exact max leak on a fine grid (ties within 2% go to the smaller m), pulses < 1e-3 T dropped.
# Unlike v3/v4 there is no t_i <= T/3 cap (only sum t_i = T), and T = c pi / g is a knob.
# Zero phases (pure cos(t_i H)), so a perfect filter keeps the full ground-state weight. For any trial with
# ground-state weight gamma one block gives 1 - F <= (1 - gamma) / gamma * max leak (exact evolution).
# (Same optimizer as ORNL/qpf/design_plus.py, minimax path, cap removed; copied here so PROJECT is self-contained.)
V5_C = (1.0, 1.5, 2.0)
_BETAS = (2.0, 8.0, 32.0, 128.0, 512.0, 2048.0)


def _log_f2(E, t):
    x = np.outer(E, t)
    return np.log(np.maximum(np.cos(x) ** 2, 1e-300)).sum(1), np.tan(x)


def _softmax(t, E, beta):
    """(1 / beta) log mean_k exp(beta log f(E_k)^2) and its gradient; beta -> inf gives log max f^2."""
    ell, tan = _log_f2(E, t)
    a = beta * ell
    amax = a.max()
    w = np.exp(a - amax)
    Z = w.sum()
    w /= Z
    return (amax + np.log(Z) - np.log(len(E))) / beta, (w[:, None] * (-2.0 * E[:, None] * tan)).sum(0)


def max_leak(g, t, n=20001):
    """max_{E in [g, 1]} prod_i cos^2(t_i E) on a fine grid."""
    return float(np.exp(_log_f2(np.linspace(g, 1, n), np.asarray(t, float))[0].max()))


def _solve(E, T, m, starts):
    bnds = [(0.0, T)] * m
    cons = [{"type": "eq", "fun": lambda t: np.sum(t) - T, "jac": lambda t: np.ones_like(t)}]
    best = None
    for t in starts:
        t = np.clip(t, 0, T)
        t = t * T / t.sum()
        for b in _BETAS:
            r = minimize(_softmax, t, args=(E, b), jac=True, method="SLSQP", bounds=bnds, constraints=cons,
                         options=dict(maxiter=500, ftol=1e-12))
            t = np.clip(r.x, 0, T)
        val = _softmax(t, E, _BETAS[-1])[0]
        if best is None or val < best[0]:
            best = (val, t)
    return best[1]


def design_v5(g, c=1.0, ms=range(4, 13), n_random=22, seed=0, drop=1e-3):
    """Minimax times on the scaled spectrum {0} u [g, 1], sum t_i = T = c pi / g, no per-pulse cap."""
    T = c * np.pi / g
    rng = np.random.default_rng(seed)
    E = np.linspace(g, 1, int(max(400, 10 * T * (1 - g))))
    best = None
    for m in ms:
        starts = [1.0 / 2.0 ** np.arange(m), np.ones(m)] + [rng.dirichlet(np.ones(m)) for _ in range(n_random)]
        t = _solve(E, T, m, [T * s / s.sum() for s in starts])
        t = np.sort(t[t > drop * T])
        t = t * T / t.sum()
        s = max_leak(g, t)
        if best is None or s < best[0] * (1 - 0.02):
            best = (s, t)
    t = best[1]
    return dict(times=t, phases=np.zeros(len(t)), m=len(t), cost=max_leak(g, t), f0=1.0, c=c)
