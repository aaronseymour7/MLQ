# PROJECT / QSP: the QSP step (N = 6)

There is no Trotterisation and no circuit for H yet. The global gap is used and there is no J² stage. QETU builds on this step next.

| piece | done by |
|--|--|
| Hamiltonian (dimerised J1-J2, open, J2 = 0.2411) | qiskit `SparsePauliOp`, numpy ED in the S^z = 0 sector |
| QSP phases | **pyqsp** `QuantumSignalProcessingPhases(..., method="sym_qsp", chebyshev_basis=True)`, i.e. the symmetric-QSP Newton solver (Dong, Lin, Ni, Wang) |
| check of the phases | pyqsp `SymmetricQSPProtocol` response on the spectrum, and **PennyLane** `qml.poly_to_angles` + `qml.qsvt` at d ≤ 24 (`pennylane_check.py`) |
| filter polynomial | Dong–Lin–Tong Eq. (11) min-max design, c = 0.999, η = 0.1. No package has it; it is the small linear program `filter_design.py` |

The QSP variable is x = cos(((π − 2η)(E − E0)/W + η)/2), the DLT mapping that QETU will realise with controlled time evolutions.

## Outputs (`out/`)
- `qsp_step.csv`, one row per (δ → global gap, γ, ε):
  - Chebyshev order d and number of phases (d + 1);
  - signal calls (d; each becomes one controlled time evolution in QETU);
  - solver iterations and phase residual;
  - F at the ground state and the worst stop-band |F|;
  - success probability p and infidelity. These are evaluated from the solved phases, not from the target polynomial.
- `qsp_order_vs_eps.csv`: infidelity against d for every (gap, γ).
- `fig_qsp_step.png`.

## First reading
- **Phase solving is not a bottleneck.** pyqsp converges in at most 9 Newton iterations, with residual ≤ 5e-14 for d up to 96. PennyLane gives the same polynomial with the same d + 1 angles.
- **Chebyshev order needed** (γ = 0.5):

  | global gap (J1) | ε = 1e-2 | ε = 1e-3 | ε = 1e-4 |
  |--|--|--|--|
  | 0.14 | 50 | 68 | 82 |
  | 0.49 | 14 | 28 | 34 |
  | 1.42 | 6 | 10 | 18 |

  Roughly, d grows linearly in W/Δ and logarithmically in 1/ε.
- **Success probability.** With c = 0.999 and the min-max error t shared between the pass and stop bands, F(ground) = 0.90–0.99. So p = γ·F(ground)² sits 2–20% below γ.

Run from this folder: `python qsp_step.py` (about 2 min) and `python pennylane_check.py`.

## pyqsp install note
pyqsp 0.2.0's `setup.py` fails to build with current setuptools (the `install_layout` error). It is pure Python, so copying its `pyqsp/` folder from the sdist into site-packages works.
