"""Step 3 of the N = 6 pipeline: QPF (energy stage only, global gap, no J^2), Trotterised.

Same Hamiltonians, trials, eps and control-free primitive exp(-i t Hs (x) Z_a) as PROJECT/QETU. For each
(delta -> global gap, gamma, eps):
  designs v3 (times + phases) and v4 (times) from design.py; block repeated R = 1..4 times;
  Trotter: k steps on the longest pulse, n_i = ceil(t_i k / t_max) on the others (designed times kept exactly);
  keep (design, R, k) with 1 - F <= eps at k, at the next finer k, and with the exact (untrotterised) filter
  (the same floor QETU has: d >= exact-signal order; without it Trotter bias passes designs that fail exactly); pick the cheapest CNOT per success,
  separately for full-attempt accounting and for early abort (stop at the first failed measurement).
Recorded: pulses m, repetitions R, measurements m R, Trotter steps per pulse and total, CNOT per attempt (full and
expected with early abort), p, CNOT per success, H-time per attempt sum t_i / W (units 1/J1, full and early abort).

    python run_qpf.py      # writes out/qpf.csv, out/designs.csv, out/pulse_counts.csv, out/fig_qpf.png
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "QSP"), os.path.join(os.path.dirname(HERE), "QETU")]
import qpf  # noqa: E402
from design import best_design, filt  # noqa: E402
from model import pauli_hamiltonian  # noqa: E402
from qsp_step import DELTAS, EPS, GAMMAS, N, hamiltonian, staggered_trial  # noqa: E402

KS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
RS = [1, 2, 3, 4]
OUT = os.path.join(HERE, "out")
_counts = {}


def counts(n):
    if n not in _counts:
        _counts[n] = qpf.pulse_counts(pauli_hamiltonian(0.1), -2.0, 4.0, n, N)
    return _counts[n]


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, designs = [], []
    for delta in DELTAS:
        Hm = hamiltonian(delta)
        s = np.arange(1 << N)
        sec = np.array([bin(x).count("1") for x in s]) == N // 2
        Es, Vs = np.linalg.eigh(Hm[np.ix_(sec, sec)])
        E0, W = Es[0], Es[-1] - Es[0]
        gap = Es[Es > E0 + 1e-9][0] - E0
        g0 = np.zeros(1 << N, complex); g0[sec] = Vs[:, 0]
        Psi = np.zeros((1 << N, len(GAMMAS)), complex)
        for j, gm in enumerate(GAMMAS):
            Psi[sec, j] = staggered_trial(Vs[:, 0], gm, s[sec])
        Hp = pauli_hamiltonian(delta)
        res = {}
        for method in ("v3", "v4"):
            ds = best_design(gap / W, method)
            cs = Vs.conj().T @ Psi[sec]                          # trial weights on sector eigenstates
            fs = filt(ds["times"], ds["phases"], (Es - E0) / W)
            designs.append(dict(delta=delta, gap_global=gap, W=W, method=method, m=ds["m"], cost=ds["cost"],
                                times=" ".join(f"{x:.5f}" for x in ds["times"]),
                                phases=" ".join(f"{x:.5f}" for x in ds["phases"]), T=float(np.sum(ds["times"]))))
            for k in KS:
                dt = max(ds["times"]) / k
                ns = [max(1, int(np.ceil(x / dt - 1e-9))) for x in ds["times"]]
                Us = [qpf.pulse_unitary(Hp, E0, W, x, y, n, N) for x, y, n in zip(ds["times"], ds["phases"], ns)]
                for R in RS:
                    X, P = qpf.run(Us * R, Psi, N)
                    p = P[-1]
                    inf = 1 - abs(g0.conj() @ X) ** 2 / p
                    cx = np.array([counts(n)[0] for n in ns] * R, float)
                    th = np.array(list(ds["times"]) * R) / W
                    reach = np.vstack([np.ones(len(GAMMAS)), P[:-1]])
                    a = (fs ** R)[:, None] * cs                  # exact (untrotterised) filter
                    inf_exact = 1 - abs(a[0]) ** 2 / np.sum(abs(a) ** 2, axis=0)
                    res[(method, k, R)] = dict(inf=inf, inf_exact=inf_exact, p=p, m=ds["m"], ns=ns, cx=cx.sum(), cx_abort=cx @ reach,
                                               time=th.sum(), time_abort=th @ reach, steps=sum(ns) * R)
        for j, gm in enumerate(GAMMAS):
            for eps in EPS:
                best = {}
                for (method, k, R), r in res.items():
                    if k == KS[-1]:
                        continue
                    nxt = res[(method, KS[KS.index(k) + 1], R)]
                    if r["inf"][j] > eps or nxt["inf"][j] > eps or r["inf_exact"][j] > eps:
                        continue
                    p = float(r["p"][j])
                    row = dict(delta=delta, gap_global=gap, W=W, gamma=gm, eps=eps, design=method, pulses=r["m"],
                               R=R, measurements=r["m"] * R, steps_longest_pulse=k, steps_per_pulse=" ".join(map(str, r["ns"])),
                               trotter_steps_total=r["steps"], cx_attempt=r["cx"], cx_attempt_abort=float(r["cx_abort"][j]),
                               p=p, infid=float(r["inf"][j]), infid_exact_signal=float(r["inf_exact"][j]), cx_per_success=r["cx"] / p,
                               cx_per_success_abort=float(r["cx_abort"][j]) / p, time_H_attempt=r["time"],
                               time_H_per_success=r["time"] / p, time_H_per_success_abort=float(r["time_abort"][j]) / p)
                    for acc, key in (("full", "cx_per_success"), ("early_abort", "cx_per_success_abort")):
                        if acc not in best or row[key] < best[acc][key]:
                            best[acc] = dict(row, accounting=acc)
                for acc in ("full", "early_abort"):
                    rows.append(best.get(acc, dict(delta=delta, gap_global=gap, gamma=gm, eps=eps, accounting=acc)))
        print(f"delta={delta:+.2f} gap={gap:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "qpf.csv"), index=False)
    pd.DataFrame(designs).to_csv(os.path.join(OUT, "designs.csv"), index=False)
    pd.DataFrame([dict(n=n, cx=c[0], rz=c[1], depth=c[2]) for n, c in sorted(_counts.items())]).to_csv(
        os.path.join(OUT, "pulse_counts.csv"), index=False)
    plot(df)
    q = df[(df.gamma == 0.5)]
    print(q[["gap_global", "eps", "accounting", "design", "pulses", "R", "steps_longest_pulse", "trotter_steps_total",
             "cx_attempt", "p", "cx_per_success", "cx_per_success_abort", "time_H_attempt"]].round(3).to_string())


def plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    q = pd.read_csv(os.path.join(os.path.dirname(HERE), "QETU", "out", "qetu.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    cols = ["#257de0", "#f47230", "#00b894"]
    for c, eps in zip(cols, EPS):
        for acc, ls in (("full", "-o"), ("early_abort", ":s")):
            r = df[(df.eps == eps) & (df.gamma == 0.5) & (df.accounting == acc)].sort_values("gap_global")
            col = "cx_per_success" if acc == "full" else "cx_per_success_abort"
            ax[0].plot(r.gap_global, r[col], ls, ms=3, color=c,
                       label=f"QPF ε = {eps:g}" + (", early abort" if acc != "full" else ""))
        r = q[(q.eps == eps) & (q.gamma == 0.5)].sort_values("gap_global")
        ax[0].plot(r.gap_global, r.cx_per_success, "--", color=c, lw=1, alpha=0.6, label=f"QETU ε = {eps:g}")
        r = df[(df.eps == eps) & (df.gamma == 0.5) & (df.accounting == "full")].sort_values("gap_global")
        ax[1].plot(r.gap_global, r.time_H_per_success, "-o", ms=3, color=c, label=f"QPF ε = {eps:g}")
        r = q[(q.eps == eps) & (q.gamma == 0.5)].sort_values("gap_global")
        ax[1].plot(r.gap_global, r.time_H_per_success, "--", color=c, lw=1, alpha=0.6, label=f"QETU ε = {eps:g}")
    for a, yl in zip(ax, ("CNOT per success (γ = 0.5)", "H evolution time per success (1/J1, γ = 0.5)")):
        a.set_xscale("log"); a.set_yscale("log"); a.grid(alpha=0.3, which="both", lw=0.5)
        a.set_xlabel("global gap Δ (J1)"); a.set_ylabel(yl); a.legend(frameon=False, fontsize=7)
    fig.suptitle("N = 6 dimerised J1-J2: QPF (energy stage, no J²) vs vanilla QETU, same Trotter primitive",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_qpf.png"), dpi=150)


if __name__ == "__main__":
    main()
