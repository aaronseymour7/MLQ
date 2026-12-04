"""Thin glue for compare.ipynb. All methods come from ../QSP, ../QETU, ../QPF; nothing new is implemented here.

Conventions shared by every folder: H = sum_b J_b (XX + YY + ZZ)_b / 4 on an open dimerised J1-J2 chain,
Hs = (H - E0)/W with exact E0, W (oracle setting), global gap, no J^2 stage, the control-free primitive
exp(-i t Hs (x) Z_a) with second-order Trotter, CNOT counts from a level-3 qiskit transpile (all-to-all).
"""
import os
import sys
import warnings

import numpy as np
from qiskit.quantum_info import SparsePauliOp

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("QSP", "QETU", "QPF")]
import qetu as _qetu  # noqa: E402
import qpf as _qpf  # noqa: E402
from design import V5_C, best_design, design, design_v5, filt  # noqa: E402
from filter_design import minmax, sigmas, x_of  # noqa: E402
from qsp_step import phases, response  # noqa: E402


# ---------- Hamiltonian, ED, trial ----------
def hamiltonian(N=6, J1=1.0, J2=0.2411, delta=0.0):
    b = [(i, i + 1, J1 * (1 + delta * (-1) ** i)) for i in range(N - 1)] + [(i, i + 2, J2) for i in range(N - 2)]
    return SparsePauliOp.from_sparse_list([(P + P, [i, j], J / 4) for i, j, J in b for P in "XYZ"], num_qubits=N)


class ED:
    """Exact spectrum of H in the S^z = 0 sector (trials live there; for even N it holds E0, Emax and the gap)."""
    def __init__(self, H, N):
        self.N = N
        self.M = H.to_matrix().real
        s = np.arange(1 << N)
        self.sec = np.array([bin(x).count("1") for x in s]) == N // 2
        E, V = np.linalg.eigh(self.M[np.ix_(self.sec, self.sec)])
        self.E = E
        self.V = np.zeros((1 << N, len(E)), complex); self.V[self.sec] = V
        self.E0, self.W = E[0], E[-1] - E[0]
        self.gap = E[E > E[0] + 1e-9][0] - E[0]
        self.g0 = self.V[:, 0]

    def energy(self, psi):
        psi = psi / np.linalg.norm(psi)
        return float(np.real(psi.conj() @ self.M @ psi))

    def fidelity(self, psi):
        return float(abs(self.g0.conj() @ psi) ** 2 / np.real(psi.conj() @ psi))


def neel(N):
    """|0101...>: qubit i is 1 for odd i (qiskit little-endian index)."""
    psi = np.zeros(1 << N, complex)
    psi[sum(1 << i for i in range(1, N, 2))] = 1
    return psi


# ---------- QPF ----------
def _qpf_candidates(g, method, fixed_R):
    """(label, design) pairs to try. v5: one per total time c in V5_C. v3/v4: the authors' choice of m (lowest design
    cost), or, when R is fixed, every m = 4..12 so the pulse count can make up for the missing repeats."""
    if method == "v5":
        return [(f"v5, T={c:g} pi/gap", design_v5(g, c)) for c in V5_C]
    if not fixed_R:
        return [(method, best_design(g, method))]
    out = []
    for m in range(4, 13):
        ds = design(g, m, method)
        if method == "v3" and ds["f0"] ** 2 < 0.85:         # SLSQP exit with infeasible phases
            continue
        out.append((f"{method}, m={ds['m']}", ds))
    return out


def run_qpf(H, ed, psi, eps, method="v3", Rs=(1, 2, 3, 4), ks=(1, 2, 3, 4, 6, 8, 12, 16), R=None):
    """QPF on the global gap. method 'v3' / 'v4': authors' design (T = pi/gap, t_i <= T/3); 'v5': minimax, no
    per-pulse cap, T = c pi/gap for c in V5_C. Picks the cheapest (design, R, k) that passes eps at k, at the next k,
    and with the exact filter. R=1 (or any int) locks the block repetition; v3/v4 then also scan m = 4..12.
    If nothing reaches eps, returns the setting with the lowest exact-filter infidelity (Trotter-converged k) and
    meets_eps=False instead of None."""
    N = ed.N
    if R is not None:
        Rs = (R,)
    g = ed.gap / ed.W
    c = ed.V.conj().T @ psi
    lam = (ed.E - ed.E0) / ed.W
    cands = []                                                  # (exact infidelity, label, design, R)
    for label, ds in _qpf_candidates(g, method, R is not None):
        fE = filt(ds["times"], ds["phases"], lam)
        for RR in Rs:
            a = fE ** RR * c
            cands.append((1 - abs(a[0]) ** 2 / np.sum(abs(a) ** 2), label, ds, RR))

    def trotter(label, ds, RR, accept):
        """Smallest k in ks for which accept(infidelity at k, at the next k) holds; returns the result dict or None."""
        cache = {}
        for i, k in enumerate(ks[:-1]):
            res = []
            for kk in (k, ks[i + 1]):
                if kk not in cache:
                    dt = max(ds["times"]) / kk
                    ns = [max(1, int(np.ceil(t / dt - 1e-9))) for t in ds["times"]]
                    cache[kk] = (ns, [_qpf.pulse_unitary(H, ed.E0, ed.W, t, d, n, N)
                                      for t, d, n in zip(ds["times"], ds["phases"], ns)])
                ns, Us = cache[kk]
                X, P = _qpf.run(Us * RR, psi[:, None], N)
                res.append((X[:, 0], P[:, 0], ns))
            if accept(1 - ed.fidelity(res[0][0]), 1 - ed.fidelity(res[1][0])):
                X, P, ns = res[0]
                pc = {n: _qpf.pulse_counts(H, ed.E0, ed.W, n, N) for n in set(ns)}   # (CNOT, Rz, depth) per pulse
                cx = np.array([pc[n][0] for n in ns] * RR, float)
                dep = np.array([pc[n][2] for n in ns] * RR, float)     # pulses run one after another
                reach = np.r_[1.0, P[:-1]]
                p = float(P[-1])
                return dict(method=f"QPF ({label})", settings=f"{ds['m']} pulses x R={RR}, {k} Trotter steps on longest",
                            queries=ds["m"] * RR, trotter_steps=sum(ns) * RR, p=p, infidelity=1 - ed.fidelity(X),
                            E=ed.energy(X), cx_attempt=cx.sum(), cx_per_success=cx.sum() / p,
                            cx_per_success_early_abort=float(cx @ reach) / p,
                            depth_attempt=dep.sum(), depth_per_success=dep.sum() / p,
                            depth_per_success_early_abort=float(dep @ reach) / p,
                            time_H_per_success=RR * float(np.sum(ds["times"])) / ed.W / p, design=ds, state=X,
                            meets_eps=True)
        return None

    best = None
    for inf_exact, label, ds, RR in cands:
        if inf_exact > eps:                                     # exact filter must pass
            continue
        out = trotter(label, ds, RR, lambda a, b: a <= eps and b <= eps)
        if out is not None and (best is None or out["cx_per_success"] < best["cx_per_success"]):
            best = out
    if best is None:                                            # nothing reaches eps: report the closest
        inf_exact, label, ds, RR = min(cands, key=lambda x: x[0])
        best = trotter(label, ds, RR, lambda a, b: abs(a - b) <= 0.1 * b)
        best["meets_eps"] = False
        best["settings"] += f"  [does NOT reach eps={eps:g}: best exact-filter 1-F = {inf_exact:.1e}]"
    return best


# ---------- QSP + QETU ----------
def qsp_insight(ed, psi, eps, dmax=200):
    """Smallest even Chebyshev order d whose QSP response (pyqsp phases, exact signal) reaches 1 - F <= eps."""
    xs = x_of((ed.E - ed.E0) / ed.W)
    c = ed.V.conj().T @ psi
    for d in range(2, dmax + 1, 2):
        coef, t = minmax(d, *sigmas(ed.gap / ed.W))
        phis, prot, iters = phases(coef, d)
        a = response(prot, xs) * c
        inf = 1 - abs(a[0]) ** 2 / np.sum(abs(a) ** 2)
        if inf <= eps:
            return dict(d=d, coef=coef, phis=phis, prot=prot, minmax_err=t, infidelity_exact=float(inf),
                        p_exact=float(np.sum(abs(a) ** 2)), x=xs, newton_iters=iters)
    raise ValueError("no d <= dmax")


def run_qetu(H, ed, psi, eps, q, ns=(1, 2, 3, 4, 6, 8)):
    """QETU circuit with q['d'] queries (d >= exact-signal order, raised if Trotter needs it); smallest n passing at n
    and n + 1."""
    N = ed.N
    Uq = {}
    for d in range(q["d"], q["d"] + 40, 2):
        coef, _ = minmax(d, *sigmas(ed.gap / ed.W))
        ph = _qetu.ancilla_phases(phases(coef, d)[0])
        for i, n in enumerate(ns[:-1]):
            Xs = []
            for nn in (n, ns[i + 1]):
                if nn not in Uq:
                    Uq[nn] = _qetu.query_unitary(H, ed.E0, ed.W, nn, N)
                Xs.append(_qetu.run_fast(Uq[nn], ph, psi[:, None], N)[:, 0])
            if all(1 - ed.fidelity(x) <= eps for x in Xs):
                X = Xs[0]
                p = float(np.real(X.conj() @ X))
                qc_ = _qetu.query_counts(H, ed.E0, ed.W, n, N)
                cx, dep = qc_[0] * d, qc_[2] * d
                return dict(method="QETU", settings=f"d={d} queries, {d + 1} phases, {n} Trotter step(s)/query",
                            queries=d, trotter_steps=d * n, p=p, infidelity=1 - ed.fidelity(X), E=ed.energy(X),
                            cx_attempt=float(cx), cx_per_success=cx / p, cx_per_success_early_abort=np.nan,
                            depth_attempt=float(dep), depth_per_success=dep / p, depth_per_success_early_abort=np.nan,
                            time_H_per_success=d * _qetu.TAU / ed.W / p, state=X)
    raise ValueError("no (d, n) found")
