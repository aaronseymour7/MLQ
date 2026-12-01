"""Step 2 of the N = 6 pipeline: QETU with Trotterised control-free queries. Global gap, no J^2 stage.

Same Hamiltonians, trials, eps and filter design (DLT Eq. 11) as PROJECT/QSP, phases from pyqsp. For each
(delta -> global gap, gamma, eps):
  start from the QSP step's Chebyshev order d0 (exact signal), scan d = d0 .. d0 + 10 (even) and Trotter steps per
  query n = 1 .. 8 (second-order Suzuki-Trotter, qiskit PauliEvolutionGate); keep (d, n) with 1 - F <= eps at n and at
  n + 1, and pick the one with the fewest CNOTs per success.
Recorded: Chebyshev order d, phases d + 1, controlled time evolutions d, Trotter steps per evolution n and total d n,
CNOT / non-Clifford Rz / depth per query (transpiled, level 3, all-to-all), CNOT per attempt and per success, success
probability p, infidelity, Hamiltonian evolution time per attempt d tau / W (units of 1/J1), measurements (1).
The full table of 1 - F against (d, n) is kept too (Trotter steps vs Chebyshev order).

    python run_qetu.py              # writes out/qetu.csv, out/qetu_trotter_vs_order.csv, out/fig_qetu.png
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "QSP")]
import qetu  # noqa: E402
from model import pauli_hamiltonian  # noqa: E402
from qsp_step import DELTAS, EPS, GAMMAS, N, hamiltonian, phases, staggered_trial  # noqa: E402
from filter_design import minmax, F, sigmas, x_of  # noqa: E402

NS = [1, 2, 3, 4, 5, 6, 8]
OUT = os.path.join(HERE, "out")


def main():
    os.makedirs(OUT, exist_ok=True)
    qsp = pd.read_csv(os.path.join(os.path.dirname(HERE), "QSP", "out", "qsp_step.csv"))
    counts = {n: qetu.query_counts(pauli_hamiltonian(0.1), -2.0, 4.0, n, N) for n in NS + [NS[-1] + 2]}
    rows, table = [], []
    for delta in DELTAS:
        Hm = hamiltonian(delta)
        E, V = np.linalg.eigh(Hm)
        s = np.arange(1 << N)
        sec = np.array([bin(x).count("1") for x in s]) == N // 2
        Es, Vs = np.linalg.eigh(Hm[np.ix_(sec, sec)])
        E0, W = Es[0], Es[-1] - Es[0]
        gap = Es[Es > E0 + 1e-9][0] - E0
        g0 = np.zeros(1 << N, complex); g0[sec] = Vs[:, 0]
        Psi = np.zeros((1 << N, len(GAMMAS)), complex)
        for j, gm in enumerate(GAMMAS):
            Psi[sec, j] = staggered_trial(Vs[:, 0], gm, s[sec])
        Uq = {n: qetu.query_unitary(pauli_hamiltonian(delta), E0, W, n, N) for n in NS + [NS[-1] + 2]}
        sub = qsp[np.isclose(qsp.delta, delta)]
        res = {}
        for d in range(int(sub.cheb_order.min()), int(sub.cheb_order.max()) + 12, 2):
            coef, _ = minmax(d, *sigmas(gap / W))
            ph = qetu.ancilla_phases(phases(coef, d)[0])
            for n in NS + [NS[-1] + 2]:
                X = qetu.run_fast(Uq[n], ph, Psi, N)
                p = np.sum(abs(X) ** 2, axis=0)
                inf = 1 - abs(g0.conj() @ X) ** 2 / p
                res[(d, n)] = (inf, p)
                for j, gm in enumerate(GAMMAS):
                    table.append(dict(delta=delta, gap_global=gap, gamma=gm, d=d, n=n, infid=inf[j], p=p[j]))
        for j, gm in enumerate(GAMMAS):
            for eps in EPS:
                d0 = int(sub[(sub.gamma == gm) & (sub.eps == eps)].cheb_order.iloc[0])
                best = None
                for d in range(d0, d0 + 12, 2):
                    for i, n in enumerate(NS):
                        nxt = (NS + [NS[-1] + 2])[i + 1]
                        if (d, n) not in res or res[(d, n)][0][j] > eps or res[(d, nxt)][0][j] > eps:
                            continue
                        cx, rz, depth = counts[n]
                        p = float(res[(d, n)][1][j])
                        cand = dict(delta=delta, gap_global=gap, W=W, gamma=gm, eps=eps, cheb_order_exact=d0,
                                    cheb_order=d, n_phases=d + 1, controlled_evolutions=d, trotter_steps_per_evolution=n,
                                    trotter_steps_total=d * n, cx_per_query=cx, rz_per_query=rz, depth_per_query=depth,
                                    cx_attempt=d * cx, rz_attempt=d * rz, depth_attempt=d * depth, p=p,
                                    infid=float(res[(d, n)][0][j]), cx_per_success=d * cx / p,
                                    time_H_attempt=d * qetu.TAU / W, time_H_per_success=d * qetu.TAU / W / p,
                                    measurements=1, ancillas=1)
                        if best is None or cand["cx_per_success"] < best["cx_per_success"]:
                            best = cand
                        break                            # smallest valid n for this d
                rows.append(best or dict(delta=delta, gap_global=gap, gamma=gm, eps=eps, cheb_order_exact=d0))
        print(f"delta={delta:+.2f} gap={gap:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "qetu.csv"), index=False)
    pd.DataFrame(table).to_csv(os.path.join(OUT, "qetu_trotter_vs_order.csv"), index=False)
    pd.DataFrame([dict(n=n, cx=c[0], rz=c[1], depth=c[2]) for n, c in counts.items()]).to_csv(
        os.path.join(OUT, "query_counts.csv"), index=False)
    plot(df, pd.DataFrame(table))
    print(df[df.gamma == 0.5][["gap_global", "eps", "cheb_order_exact", "cheb_order", "trotter_steps_per_evolution",
                               "cx_per_query", "cx_attempt", "p", "cx_per_success", "time_H_attempt"]].round(3).to_string())


def plot(df, tb):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    cols = ["#257de0", "#f47230", "#00b894"]
    for c, eps in zip(cols, EPS):
        q = df[(df.eps == eps) & (df.gamma == 0.5)].sort_values("gap_global")
        ax[0].plot(q.gap_global, q.cx_per_success, "-o", ms=3, color=c, label=f"ε = {eps:g}")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].grid(alpha=0.3, which="both", lw=0.5)
    ax[0].set_xlabel("global gap Δ (J1)"); ax[0].set_ylabel("CNOT per success (γ = 0.5)"); ax[0].legend(frameon=False)
    dl = 0.0
    q = tb[(tb.delta == dl) & (tb.gamma == 0.5)]
    for c, n in zip(["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600"], [1, 2, 3, 4, 8]):
        r = q[q.n == n].sort_values("d")
        ax[1].plot(r.d, r.infid, color=c, lw=1.4, label=f"{n} Trotter step{'s' if n > 1 else ''}/query")
    ax[1].set_yscale("log"); ax[1].grid(alpha=0.3, which="both", lw=0.5)
    ax[1].set_xlabel("Chebyshev order d (= controlled evolutions)"); ax[1].set_ylabel("1 − F (γ = 0.5)")
    ax[1].set_title(f"Δ = {q.gap_global.iloc[0]:.2f}: Trotter steps vs order", fontsize=9)
    ax[1].legend(frameon=False, fontsize=8)
    fig.suptitle("N = 6 dimerised J1-J2, QETU (Trotterised control-free queries)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_qetu.png"), dpi=150)


if __name__ == "__main__":
    main()
