"""Checks of the QETU circuit (N = 6).

1. The full Qiskit circuit (qetu.build, PauliEvolution gates decomposed into Trotter steps, ancilla post-selected) and the
   fast simulator used by run_qetu.py (one query unitary from the same decomposed gates, repeated d times) agree.
2. As the Trotter steps per query grow, the post-selected amplitude on every one of the 64 eigenstates converges to the
   designed filter F(x) (DLT Eq. 11), i.e. the circuit is QETU with exactly the QSP polynomial.
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "QSP")]
import qetu  # noqa: E402
from model import pauli_hamiltonian  # noqa: E402
from qsp_step import hamiltonian, phases, N  # noqa: E402
from filter_design import minmax, F, sigmas, x_of  # noqa: E402

for delta, d in ((0.0, 10), (0.0, 12), (0.3, 14)):
    Hm = hamiltonian(delta)
    E, V = np.linalg.eigh(Hm)
    E0, W = E[0], E[-1] - E[0]
    gap = E[E > E0 + 1e-9][0] - E0
    coef, _ = minmax(d, *sigmas(gap / W))
    ph = qetu.ancilla_phases(phases(coef, d)[0])
    Hp = pauli_hamiltonian(delta)
    qc = qetu.build(Hp, E0, W, ph, 1, N)
    fast = qetu.run_fast(qetu.query_unitary(Hp, E0, W, 1, N), ph, V[:, :4].astype(complex), N)
    circ = np.stack([qetu.postselected(qc, V[:, k].astype(complex), N) for k in range(4)], axis=1)
    print(f"delta={delta}, d={d}: circuit vs fast simulator, 1 Trotter step/query: {np.max(abs(circ - fast)):.1e}")
    want = F(coef, x_of((E - E0) / W))
    for n in (1, 4, 16, 64):
        amp = np.einsum("ik,ik->k", V.conj(), qetu.run_fast(qetu.query_unitary(Hp, E0, W, n, N), ph, V.astype(complex), N))
        print(f"    {n:2d} Trotter steps/query: max over 64 eigenstates |amplitude - F(x)| = {np.max(abs(amp - want)):.1e}")
