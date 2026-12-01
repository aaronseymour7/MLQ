"""Checks of the QPF circuit (N = 6).
1. The Qiskit Statevector simulation of a decomposed pulse equals the fast pulse-unitary simulator.
2. As Trotter steps grow, the post-selected amplitude after the designed pulses on every one of the 64 eigenstates
   converges to the designed filter prod_i cos(t_i lam + delta_i).
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "QSP"), os.path.join(os.path.dirname(HERE), "QETU")]
import qpf  # noqa: E402
from design import best_design, filt  # noqa: E402
from model import pauli_hamiltonian  # noqa: E402
from qsp_step import hamiltonian, N  # noqa: E402

for delta, method in ((0.0, "v3"), (0.3, "v4")):
    Hm = hamiltonian(delta)
    E, V = np.linalg.eigh(Hm)
    E0, W = E[0], E[-1] - E[0]
    gap = E[E > E0 + 1e-9][0] - E0
    ds = best_design(gap / W, method)
    Hp = pauli_hamiltonian(delta)
    t, dl = ds["times"][0], ds["phases"][0]
    a = qpf.postselected_circuit(Hp, E0, W, t, dl, 2, N, V[:, 0].astype(complex))
    b = qpf.pulse_unitary(Hp, E0, W, t, dl, 2, N)[:1 << N, :1 << N] @ V[:, 0]
    print(f"delta={delta}, {method}, m={ds['m']}: circuit vs fast, one pulse: {np.max(abs(a - b)):.1e}")
    want = filt(ds["times"], ds["phases"], (E - E0) / W)
    for k in (1, 4, 16, 64):                                 # k Trotter steps on the longest pulse
        dt = max(ds["times"]) / k
        ns = [max(1, int(np.ceil(x / dt - 1e-9))) for x in ds["times"]]
        Us = [qpf.pulse_unitary(Hp, E0, W, x, y, n, N) for x, y, n in zip(ds["times"], ds["phases"], ns)]
        X, _ = qpf.run(Us, V.astype(complex), N)
        amp = np.einsum("ik,ik->k", V.conj(), X)
        print(f"    {k:2d} steps on longest pulse: max over 64 eigenstates |amplitude - prod cos| = "
              f"{np.max(abs(amp - want)):.1e}")
