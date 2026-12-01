"""QPF pulse design: Stetcu, Baroni, Carlson, PRC 108, L031306 (2023), arXiv:2211.10545, energy stage only,
following the authors' design notebook (A. Baroni, optimize_times_phases.ipynb; copy in ORNL/reference/).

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
# Reuses the optimizer from ORNL/qpf/design_plus.py (PR #23): soft-max of log prod cos^2(t_i E) over [g, 1] with a
# temperature schedule (-> worst-case leakage), analytic gradients, multistart SLSQP, m = 4..12, short pulses dropped.
# v5 removes the authors' t_i <= T/3 cap (cap_frac = 1: only sum t_i = T) and treats T = c pi / g as a knob.
# Zero phases (pure cos(t_i H)), so a perfect filter keeps the full ground-state weight.
def _design_plus():
    import importlib.util, os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "ORNL", "qpf", "design_plus.py")
    spec = importlib.util.spec_from_file_location("ornl_design_plus", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V5_C = (1.0, 1.5, 2.0)


def design_v5(g, c=1.0):
    """Minimax times: minimise the worst leaked level max_{E in [g, 1]} prod cos^2(t_i E), sum t_i = c pi / g,
    no per-pulse cap."""
    r = _design_plus().design(g, objective="minimax", c=c, cap_frac=1.0)
    return dict(times=r["times"], phases=r["phases"], m=r["m"], cost=r["max_leak"], f0=1.0, c=c)
