# QETU, step 2 (N = 6, global gap, no J²)

Takes the QSP step (`../QSP`) and makes it a circuit on the chain. The same model, trial states, ε, filter design and phases from pyqsp are used. The only new things are the circuit and the Trotter steps.

```
model.py      H as a qiskit SparsePauliOp: Σ J/4 (XX + YY + ZZ), N = 6, J1 = 1, J2 = 0.2411, the QSP step's δ values
qetu.py       circuit (qiskit), ancilla phases, post-selection, fast simulator, transpiled gate counts per query
check.py      circuit = fast simulator to 1e-15; amplitude → F(x) on all 64 eigenstates as Trotter steps grow
run_qetu.py   the scan → out/qetu.csv, out/qetu_trotter_vs_order.csv, out/query_counts.csv, out/fig_qetu.png
```
Run `python check.py`, then `python run_qetu.py` (about 1 minute).

## Circuit (Dong, Lin, Tong, PRX Quantum 3, 040305 (2022), Sec. VI; one ancilla, no LCU)
- **Query.** One query is H_a · exp(+iτ Hs ⊗ Z_a) · exp(+i(η/2) Z_a) · H_a, with Hs = (H − E0)/W, τ = (π − 2η)/2 and η = 0.1.
  - It is control-free in the sense of DLT Sec. VI: exp(+iτ Hs ⊗ Z_a) = |0⟩⟨0| ⊗ U + |1⟩⟨1| ⊗ U†, the same unitary DLT build from controlled U and U† (or by conjugating with an anticommuting Pauli K, their Cor. 17). Here it is realised directly as Z_a-coupled Pauli rotations. A K-conjugation would need about 4 K-groups for the frustrated J1-J2 chain.
  - The Hadamards turn it into the pyqsp signal W(x), with x = cos(((π − 2η)Hs + η)/2).
- **Trotter.** exp(+iτ Hs ⊗ Z_a) is a qiskit `PauliEvolutionGate` with second-order Suzuki-Trotter and n steps.
- **Phases.** There are d + 1 Rz phases on the ancilla, the pyqsp `sym_qsp` phases from the QSP step.
  - Both end phases are shifted by −π/4, and the ancilla is prepared and measured in |+i⟩ (S·H in, H·S† out).
  - With that, the post-selected amplitude is exactly +F(x), the real filter, rather than Im of it.
- **Measurement.** One ancilla measurement per attempt.
- **Costs.**
  - Chebyshev order d gives d queries (evolutions coupled to the ancilla) and d + 1 phases.
  - CNOT, Rz and depth per query are from a level-3 transpile to {cx, rz, sx, x}, all-to-all connectivity. The count does not depend on the angles.

| Trotter steps per query | 1 | 2 | 4 | 8 |
|--|--|--|--|--|
| CNOT per query | 144 | 283 | 552 | 1112 |
| Rz per query | 51 | 98 | 196 | 402 |

That is about 140 CNOT per Trotter step: 9 bonds (5 J1, 4 J2) × XX, YY, ZZ = 27 terms, each of which becomes a 3-qubit Z_a-coupled Pauli rotation. For reference, one plain step (no ancilla) is 48 CNOT, and one step made controlled with qiskit's generic `.control()` is 192.

## Checks (`check.py`)
- **Circuit and simulator agree.** The full qiskit circuit and the fast simulator agree to 1e-15.
- **Convergence to F.** max |amplitude − F(x)| over all 64 eigenstates falls with the number of Trotter steps per query:

  | | 1 | 4 | 16 | 64 |
  |--|--|--|--|--|
  | δ = 0, d = 10 | 1.2e-2 | 7.8e-4 | 4.9e-5 | 3.0e-6 |
  | δ = 0.3, d = 14 | 3.2e-3 | 2.1e-4 | 1.3e-5 | 8.0e-7 |

  This is second order, 16x per factor of 4.

## Results (`out/qetu.csv`)
Selection rule: the cheapest (d, n) with 1 − F ≤ ε at n and at n + 1 Trotter steps. Here d is scanned from the QSP step's order upward.

Two findings hold at every point (all 54):
- **One Trotter step per query is enough.**
- **d equals the exact-signal QSP order.** Trotter error does not cost any extra degree. Note: the scan starts at the exact-signal order d0 by design (`run_qetu.py`), so the exact signal must pass too. Without that floor, a favourable Trotter bias would let a smaller d pass in 11 of 54 cases. The n / n + 1 rule cannot catch that, because the bias has the same sign at n and n + 1.

The reason is that the Strang step is symmetric (S(−τ) = S(τ)†), so the Trotterised query is exactly QETU on an effective H_eff = H + O(τ²). The filter still projects, but onto the ground state of H_eff.
- **Fidelity floor.** The overlap with the true ground state sets a floor: about 6e-6 at n = 1 (Δ = 0.49). It falls as 1/n⁴ (1.1e-5, 6.8e-7, 4.2e-8 for n = 1, 2, 4), while the amplitude error falls as 1/n². So more Trotter steps only matter for ε well below 1e-4 (see the right panel of `fig_qetu.png`).
- **Spectrum shift at n = 1.** H_eff also moves the spectrum relative to the fixed filter. Its ground state shifts up by about 1e-3 in Hs, off σ_max, so p drops by up to 3%. Its gap is 0.2–2.6% wider, so the n = 1 infidelity can be lower than the exact-signal value, by up to 2.7x here. That bias happens to be favourable for this model, but it is not guaranteed in general.

γ = 0.5 (trial overlap 0.5):

| global gap | ε | d (= queries) | phases | CNOT / attempt | p | CNOT / success | H-time / attempt (1/J1) |
|--|--|--|--|--|--|--|--|
| 0.14 | 1e-2 | 50 | 51 | 7 200 | 0.39 | 18 300 | 20.8 |
| 0.14 | 1e-4 | 82 | 83 | 11 800 | 0.48 | 24 700 | 34.2 |
| 0.49 | 1e-2 | 14 | 15 | 2 020 | 0.43 | 4 720 | 5.4 |
| 0.49 | 1e-4 | 34 | 35 | 4 900 | 0.49 | 10 000 | 13.1 |
| 1.42 | 1e-2 | 6 | 7 | 864 | 0.41 | 2 110 | 1.8 |
| 1.42 | 1e-4 | 18 | 19 | 2 590 | 0.49 | 5 250 | 5.3 |

- **Scaling.** CNOT per attempt is 144·d, so it scales exactly like the QSP order. Across a 10x change in gap it grows roughly as 1/Δ at fixed ε.
- **Overlap.** γ = 0.1 has p ≈ 0.1 and costs about 5x more per success (d is also larger). γ = 0.9 costs about 0.3–0.5x. All of these are in the CSV.
- **H-time** is d·τ/W per attempt.

## Notes and not included
- **Pass band.** The pass band is a single point: μ ± Δ/2 sit exactly on E0 and E1, so σ₊ = σ_max. DLT Eq. 11 allows this, and it is fine with exact E0 (the oracle setting, as in DLT's benchmarks), but it is sensitive to errors in E0.
- **Uncounted costs.** Trial-state preparation is not counted. The extra end phase and the S/H prep are negligible. No gate merging across queries is done, so the CNOT count is conservative.
- Kane et al.'s τ_max, which gives fewer queries for the same filter.
- Amplitude amplification.
- QSVT with an LCU block encoding. That is the next step, if wanted.
