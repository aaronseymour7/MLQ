"""Step 1 of the N = 6 pipeline: QSP only (no Trotter, no circuit for H yet). Global gap, no J^2 stage.

Packages do the standard parts:
  qiskit SparsePauliOp   the Hamiltonian H = sum_b J_b (XX + YY + ZZ)_b / 4 (dimerised J1-J2 chain, open), ED by numpy
  pyqsp (sym_qsp)        QSP phases for a given Chebyshev polynomial (symmetric QSP, Newton iteration of
                         Dong, Lin, Ni, Wang, arXiv:2307.12468); response checked with pyqsp's SymmetricQSPProtocol
  PennyLane              independent check at low degree: qml.poly_to_angles + qml.qsvt on the same polynomial
The one piece no package implements is the QETU filter design itself, Dong-Lin-Tong (PRX Quantum 3, 040305) Eq. (11):
the even Chebyshev polynomial F of degree d that is closest to c = 0.999 at the ground state and to 0 on the rest of the
spectrum (min-max, a small linear program, filter_design.py).

QSP variable (DLT): Hs = (H - E0)/(Emax - E0) in [0, 1]; x = cos(((pi - 2 eta) Hs + eta)/2), eta = 0.1. The ground state
maps to x0 = cos(eta/2), the first excited state to x1. QETU will later realise x through a controlled time evolution;
here x is just a number per eigenvalue.

For each Hamiltonian (delta -> global gap), trial (staggered knob on the exact ground state, weight gamma) and eps it
records: the smallest even Chebyshev order d with 1 - F <= eps after filtering, the number of phases (d + 1), the
number of signal-operator calls (d; each becomes one controlled time evolution in QETU), the phase-solver residual,
F(x0), the worst stop-band |F|, the success probability p and the fidelity, evaluated through the QSP response of the
solved phases (not the target polynomial).

    python qsp_step.py           # writes out/qsp_step.csv, qsp_order_vs_eps.csv and fig_qsp_step.png
"""
import contextlib
import io
import os
import sys
import warnings

import numpy as np
import pandas as pd
from qiskit.quantum_info import SparsePauliOp

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
from filter_design import minmax, F, sigmas, x_of, full_cheb  # noqa: E402  (DLT Eq. 11, c = 0.999)
from pyqsp.angle_sequence import QuantumSignalProcessingPhases  # noqa: E402
from pyqsp.sym_qsp_opt import SymmetricQSPProtocol  # noqa: E402

N, J1, J2 = 6, 1.0, 0.2411
DELTAS = [-0.2, -0.1, 0.0, 0.1, 0.3, 0.5]
GAMMAS = [0.1, 0.5, 0.9]
EPS = [1e-2, 1e-3, 1e-4]
OUT = os.path.join(HERE, "out")


def hamiltonian(delta):
    terms = []
    bonds = [(i, i + 1, J1 * (1 + delta * (-1) ** i)) for i in range(N - 1)] + [(i, i + 2, J2) for i in range(N - 2)]
    for i, j, J in bonds:
        terms += [(P + P, [i, j], J / 4) for P in "XYZ"]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=N).to_matrix().real


def staggered_trial(g0, gamma, s):
    """exp(-i e sum_i (-1)^i Z_i)|g0> with |<g0|.>|^2 = gamma (breaks S^2; most lost weight goes to S > 0).
    s: the S^z = 0 basis states (integers) that g0 is written on."""
    Z = sum((-1) ** i * (1 - 2 * ((s >> i) & 1)) for i in range(N)).astype(float)
    f = lambda e: abs(np.vdot(g0, np.exp(-1j * e * Z) * g0)) ** 2 - gamma
    es = np.linspace(0, 1.5, 3000)
    i = np.flatnonzero(np.array([f(e) for e in es]) <= 0)[0]
    from scipy.optimize import brentq
    return np.exp(-1j * brentq(f, es[i - 1], es[i], xtol=1e-14) * Z) * g0


def phases(coef, d):
    full = full_cheb(coef)
    with contextlib.redirect_stdout(io.StringIO()) as log:
        phis, red, parity = QuantumSignalProcessingPhases(full, method="sym_qsp", chebyshev_basis=True)
    iters = sum(1 for l in log.getvalue().splitlines() if l.startswith("iter:"))
    return np.asarray(phis), SymmetricQSPProtocol(reduced_phases=red, parity=parity), iters


def response(prot, x):
    """pyqsp convention: Im <0|U_Phi(x)|0> = target polynomial."""
    return np.asarray(prot.gen_response_im(np.asarray(x, float))).ravel()


def filtered(Fx, amp):
    a = Fx * amp
    p = float(np.sum(abs(a) ** 2))
    return 1 - abs(a[0]) ** 2 / p, p


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, curve = [], []
    for delta in DELTAS:
        H = hamiltonian(delta)
        s = np.arange(1 << N)
        sec = np.array([bin(x).count("1") for x in s]) == N // 2       # S^z = 0 sector
        E, V = np.linalg.eigh(H[np.ix_(sec, sec)])
        E0, W = E[0], E[-1] - E[0]
        gap = float(E[E > E0 + 1e-9][0] - E0)
        hs = (E - E0) / W
        x = x_of(hs)
        g0 = V[:, 0]
        sig = sigmas(gap / W)
        for gamma in GAMMAS:
            amp = V.T @ staggered_trial(g0, gamma, s[sec])
            dmin = {}
            for d in range(2, 400, 2):
                coef, t = minmax(d, *sig)
                inf_t, p_t = filtered(F(coef, x), amp)
                curve.append(dict(delta=delta, gap_global=gap, gamma=gamma, d=d, t_minmax=t, infid_target=inf_t,
                                  p_target=p_t))
                for eps in EPS:
                    if eps not in dmin and inf_t <= eps:
                        dmin[eps] = (d, coef, t)
                if len(dmin) == len(EPS):
                    break
            for eps, (d, coef, t) in dmin.items():
                phis, prot, iters = phases(coef, d)
                grid = np.linspace(0, 1, 4001)
                resid = float(np.max(abs(response(prot, grid) - F(coef, grid))))
                Fx = response(prot, x)
                inf, p = filtered(Fx, amp)
                rows.append(dict(delta=delta, gap_global=gap, W=W, gap_scaled=gap / W, gamma=gamma, eps=eps,
                                 cheb_order=d, n_phases=len(phis), signal_calls=d, solver_iters=iters,
                                 phase_residual=resid, t_minmax=t, F_ground=float(Fx[0]),
                                 max_stopband=float(np.max(abs(Fx[hs >= gap / W - 1e-12]))), p=p, infid=inf,
                                 p_over_gamma=p / gamma))
        print(f"delta={delta:+.2f}: global gap {gap:.3f} J1, W = {W:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "qsp_step.csv"), index=False)
    pd.DataFrame(curve).to_csv(os.path.join(OUT, "qsp_order_vs_eps.csv"), index=False)
    plot(df, pd.DataFrame(curve))
    print(df.pivot_table(index=["gap_global"], columns=["gamma", "eps"], values="cheb_order").round(0).to_string())


def plot(df, cu):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    cols = ["#257de0", "#f47230", "#00b894"]
    for c, eps in zip(cols, EPS):
        for ls, g in zip(("-", "--", ":"), GAMMAS):
            q = df[(df.eps == eps) & (df.gamma == g)].sort_values("gap_scaled")
            ax[0].plot(1 / q.gap_scaled, q.cheb_order, ls, marker="o", ms=3, color=c,
                       label=f"ε = {eps:g}" if g == GAMMAS[0] else None)
    ax[0].set_xlabel("W / Δ (global gap)"); ax[0].set_ylabel("Chebyshev order d  (phases = d + 1)")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].grid(alpha=0.3, which="both", lw=0.5)
    ax[0].legend(frameon=False, fontsize=8, title="solid/dashed/dotted: γ = 0.1/0.5/0.9", title_fontsize=7)
    for c, dl in zip(["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600", "#ee7fac"], DELTAS):
        q = cu[(cu.delta == dl) & (cu.gamma == 0.5)]
        ax[1].plot(q.d, q.infid_target, color=c, lw=1.4, label=f"Δ = {q.gap_global.iloc[0]:.2f}")
    ax[1].set_yscale("log"); ax[1].set_xlabel("Chebyshev order d"); ax[1].set_ylabel("1 − F after the filter (γ = 0.5)")
    ax[1].grid(alpha=0.3, which="both", lw=0.5); ax[1].legend(frameon=False, fontsize=8)
    fig.suptitle("N = 6 dimerised J1-J2, QSP step (exact signal, DLT Eq. 11 filter, pyqsp phases)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_qsp_step.png"), dpi=150)


if __name__ == "__main__":
    main()
