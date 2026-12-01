"""QETU circuit (Dong, Lin, Tong, PRX Quantum 3, 040305 (2022)) built in Qiskit from the QSP step's phases.

Signal. Hs = (H - E0)/W, W = Emax - E0. One query is the control-free evolution
    U = exp(+i tau Hs (x) Z_a) exp(+i (eta/2) Z_a),  tau = (pi - 2 eta)/2,
which on an eigenstate with Hs = lam acts on the ancilla as diag(e^{i theta/2}, e^{-i theta/2}),
theta = (pi - 2 eta) lam + eta, i.e. a Z-rotation with cos(theta/2) = x (the QSP variable of PROJECT/QSP).
Hadamards on the ancilla turn it into pyqsp's signal W(x) = exp(i arccos(x) X) (H Z H = X).

Phases: pyqsp's symmetric phases give <0|U|0> = P with Im P = F and a real Q. Shifting both end phases by -pi/4
makes Re(-iP) = F, and preparing/measuring the ancilla in the Y basis (|+i>) reads exactly that real part, so the
post-selected amplitude is F(x(H)) with one ancilla (ancilla_phases). Checked in check.py.

Trotterisation: qiskit PauliEvolutionGate with SuzukiTrotter(order=2, reps=n) for exp(+i tau Hs (x) Z_a); the
eta/2 part is an exact ancilla Rz. Counts: transpile to {cx, rz, sx, x}, optimisation level 3, all-to-all.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.synthesis import SuzukiTrotter

ETA = 0.1
TAU = (np.pi - 2 * ETA) / 2


def ancilla_phases(pyqsp_phases):
    """pyqsp phases (Wx convention, <0|U|0> = P with Im P = F, and Q real for symmetric phases) with both end phases
    shifted by -pi/4: then <0|U|0> = -i P, whose real part is F. Measuring the ancilla in the Y basis,
    <+i|U|+i> = Re <0|U|0> exactly when Q is real, so the post-selected amplitude is F itself (no extra ancilla)."""
    ph = np.array(pyqsp_phases, float)
    ph[0] -= np.pi / 4; ph[-1] -= np.pi / 4
    return ph


def build(H_pauli, E0, W, phases, n, N):
    """QETU circuit on N + 1 qubits, ancilla = qubit N; system qubits 0..N-1; phases from ancilla_phases().
    Ancilla prepared in |+i> = S H |0> and un-prepared by H S^dag before post-selecting 0. In between, pyqsp's Wx
    sequence e^{i phi_0 Z} prod_j [W(x) e^{i phi_j Z}], with W(x) = H U H and U = exp(+i tau Hs Z_a) exp(+i eta/2 Z_a)
    = diag(e^{i theta/2}, e^{-i theta/2}) per eigenvalue, cos(theta/2) = x."""
    Hs = ((H_pauli - SparsePauliOp("I" * N, E0)) / W).simplify()
    A = SparsePauliOp("Z").tensor(Hs)                    # qiskit order: leftmost label = highest qubit = ancilla
    ev = PauliEvolutionGate(A, time=-TAU, synthesis=SuzukiTrotter(order=2, reps=n))   # exp(+i tau Hs Z_a)
    qc = QuantumCircuit(N + 1)
    a = N
    ph = np.array(phases, float)
    qc.h(a); qc.s(a)                                     # |+i>
    qc.rz(-2 * ph[0], a)                                 # e^{i phi Z} = Rz(-2 phi)
    for p in ph[1:]:
        qc.h(a)
        qc.append(ev, range(N + 1))
        qc.rz(-ETA, a)                                   # exp(+i (eta/2) Z_a)
        qc.h(a)
        qc.rz(-2 * p, a)
    qc.sdg(a); qc.h(a)                                   # <+i|
    return qc


def postselected(qc, psi, N):
    """System state for ancilla 0 (unnormalised) after the circuit on |psi>|0_a>. The PauliEvolutionGates are
    decomposed first: Statevector would otherwise apply them as exact exponentials (no Trotter error)."""
    full = np.kron(np.array([1, 0]), psi)                # ancilla is the most significant qubit
    out = Statevector(full).evolve(qc.decompose(gates_to_decompose=["PauliEvolution"])).data
    return out[:1 << N]


def query_unitary(H_pauli, E0, W, n, N):
    """Unitary (2^(N+1) square) of one Trotterised query including its ancilla Cliffords: H_a U H_a, U as in build()."""
    from qiskit.quantum_info import Operator
    Hs = ((H_pauli - SparsePauliOp("I" * N, E0)) / W).simplify()
    qc = QuantumCircuit(N + 1)
    qc.h(N)
    qc.append(PauliEvolutionGate(SparsePauliOp("Z").tensor(Hs), time=-TAU, synthesis=SuzukiTrotter(order=2, reps=n)),
              range(N + 1))
    qc.rz(-ETA, N); qc.h(N)
    return Operator(qc.decompose(gates_to_decompose=["PauliEvolution"])).data


def run_fast(Uq, phases, Psi, N):
    """Same as postselected(build(...)) for the columns of Psi, using the query unitary (fast)."""
    d = 1 << N
    X = np.zeros((2 * d, Psi.shape[1]), complex); X[:d] = Psi
    hs = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    Sm = np.diag([1, 1j])
    prep = np.kron(Sm @ hs, np.eye(d))                   # S H on the ancilla (ancilla = most significant)
    X = prep @ X
    rz = lambda p: np.r_[np.full(d, np.exp(1j * p)), np.full(d, np.exp(-1j * p))][:, None]
    X = rz(phases[0]) * X
    for p in phases[1:]:
        X = rz(p) * (Uq @ X)
    X = prep.conj().T @ X
    return X[:d]


def query_counts(H_pauli, E0, W, n, N):
    """(CNOT, non-Clifford Rz, depth) of one transpiled query (evolution + ancilla rotations)."""
    qc = QuantumCircuit(N + 1)
    Hs = ((H_pauli - SparsePauliOp("I" * N, E0)) / W).simplify()
    qc.h(N)
    qc.append(PauliEvolutionGate(SparsePauliOp("Z").tensor(Hs), time=-TAU, synthesis=SuzukiTrotter(order=2, reps=n)),
              range(N + 1))
    qc.rz(-ETA, N); qc.h(N); qc.rz(0.123, N)
    t = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3, seed_transpiler=0)
    rz = sum(1 for g in t.data if g.operation.name == "rz"
             and abs(g.operation.params[0] / (np.pi / 2) - round(g.operation.params[0] / (np.pi / 2))) > 1e-9)
    return int(t.count_ops().get("cx", 0)), int(rz), t.depth()
