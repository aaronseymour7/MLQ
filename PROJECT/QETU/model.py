"""H as a qiskit SparsePauliOp (same chain as PROJECT/QSP/qsp_step.py)."""
from qiskit.quantum_info import SparsePauliOp

N, J1, J2 = 6, 1.0, 0.2411


def pauli_hamiltonian(delta):
    b = [(i, i + 1, J1 * (1 + delta * (-1) ** i)) for i in range(N - 1)] + [(i, i + 2, J2) for i in range(N - 2)]
    return SparsePauliOp.from_sparse_list([(P + P, [i, j], J / 4) for i, j, J in b for P in "XYZ"], num_qubits=N)
