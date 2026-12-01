"""QPF circuit in Qiskit (Stetcu, Baroni, Carlson 2023, Eq. 1-2), energy stage only.

One pulse: ancilla |0>, exp(-i (t Hs + delta) (x) Y_a), measure the ancilla; outcome 0 keeps cos(t Hs + delta)|psi>.
With Y_a = B Z_a B^dag, B = S H, the pulse is
    B^dag_a . exp(-i t Hs (x) Z_a) . exp(-i delta Z_a) . B_a
i.e. the same control-free primitive exp(-i t Hs (x) Z_a) as the QETU query (PROJECT/QETU), between ancilla Cliffords.
Hs = (H - E0)/W. Trotter: PauliEvolutionGate, second-order Suzuki-Trotter, n steps per pulse.
Each pulse ends with a measurement (mid-circuit); a failed outcome aborts the attempt (early abort).
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector
from qiskit.synthesis import SuzukiTrotter


def _hs(H_pauli, E0, W, N):
    return ((H_pauli - SparsePauliOp("I" * N, E0)) / W).simplify()


def pulse_circuit(H_pauli, E0, W, t, delta, n, N, measure=False):
    """One QPF pulse on N + 1 qubits (ancilla = qubit N, starts and is reset to |0>)."""
    a = N
    qc = QuantumCircuit(N + 1, 1) if measure else QuantumCircuit(N + 1)
    qc.sdg(a); qc.h(a)                                   # B^dag = H S^dag  (circuit order: S^dag, then H)
    qc.append(PauliEvolutionGate(SparsePauliOp("Z").tensor(_hs(H_pauli, E0, W, N)), time=t,
                                 synthesis=SuzukiTrotter(order=2, reps=n)), range(N + 1))   # exp(-i t Hs Z_a)
    qc.rz(2 * delta, a)                                  # exp(-i delta Z_a)
    qc.h(a); qc.s(a)                                     # B = S H
    if measure:
        qc.measure(a, 0)
    return qc


def full_circuit(H_pauli, E0, W, times, phases, ns, N):
    """The whole QPF attempt with mid-circuit measurements and ancilla reset (for display / export)."""
    qc = QuantumCircuit(N + 1, len(times))
    for i, (t, d, n) in enumerate(zip(times, phases, ns)):
        qc.compose(pulse_circuit(H_pauli, E0, W, t, d, n, N), inplace=True)
        qc.measure(N, i)
        qc.reset(N)
    return qc


def pulse_unitary(H_pauli, E0, W, t, delta, n, N):
    """Unitary of one Trotterised pulse (PauliEvolution decomposed, so Trotter error is included)."""
    qc = pulse_circuit(H_pauli, E0, W, t, delta, n, N)
    return Operator(qc.decompose(gates_to_decompose=["PauliEvolution"])).data


def postselected_circuit(H_pauli, E0, W, t, delta, n, N, psi):
    """Reference: Statevector simulation of one decomposed pulse on |psi>|0_a>, ancilla 0 kept."""
    qc = pulse_circuit(H_pauli, E0, W, t, delta, n, N).decompose(gates_to_decompose=["PauliEvolution"])
    return Statevector(np.kron([1, 0], psi)).evolve(qc).data[:1 << N]


def run(Us, Psi, N):
    """Apply the pulse unitaries in order, keeping ancilla 0 after each. Returns the final (unnormalised) states and
    the cumulative success probability after each pulse (rows) for each column of Psi."""
    d = 1 << N
    V = Psi.astype(complex)
    P = []
    for U in Us:
        V = U[:d, :d] @ V                                # ancilla in |0>, post-select |0>: top-left block
        P.append(np.sum(abs(V) ** 2, axis=0))
    return V, np.array(P)


def pulse_counts(H_pauli, E0, W, n, N):
    """(CNOT, non-Clifford Rz, depth) of one transpiled pulse with n Trotter steps (angle-independent)."""
    qc = pulse_circuit(H_pauli, E0, W, 0.731, 0.123, n, N)
    t = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3, seed_transpiler=0)
    rz = sum(1 for g in t.data if g.operation.name == "rz"
             and abs(g.operation.params[0] / (np.pi / 2) - round(g.operation.params[0] / (np.pi / 2))) > 1e-9)
    return int(t.count_ops().get("cx", 0)), int(rz), t.depth()
