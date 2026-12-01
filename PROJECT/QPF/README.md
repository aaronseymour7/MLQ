# QPF, step 3 (N = 6, global gap, no J² stage)

This is the Stetcu, Baroni and Carlson quantum projection filter (PRC 108, L031306 (2023), arXiv:2211.10545), energy stage only. It is kept even with the vanilla QETU in `../QETU`, which has no symmetry stage either.
- **Same as QETU:** model, δ values, trials (staggered knob γ), ε, exact E0 and W, global gap.
- **Same Trotter primitive:** exp(−i t Hs ⊗ Z_a), qiskit `PauliEvolutionGate`, second-order Suzuki-Trotter, transpiled CNOT count. So one Trotter step costs the same 144 CNOT in both methods (`out/pulse_counts.csv`).

```
design.py     authors' pulse design (A. Baroni, optimize_times_phases.ipynb): v3 times + phases, v4 times only
qpf.py        circuit: one pulse = B† · exp(−i t Hs ⊗ Z_a) · exp(−i δ Z_a) · B, B = S H (so the generator is Y_a), measure
check.py      circuit = fast simulator; amplitude → ∏cos(t_i λ + δ_i) on all 64 eigenstates as Trotter steps grow
run_qpf.py    the scan → out/qpf.csv, out/designs.csv, out/pulse_counts.csv, out/fig_qpf.png (QPF vs QETU)
```
Run `python check.py`, then `python run_qpf.py` (about 10 minutes).

## Method
- **Pulse (Eq. 1–2).** Start the ancilla in |0⟩, apply exp(−i(t Hs + δ) ⊗ Y_a), and measure. Outcome 0 keeps cos(t Hs + δ)|ψ⟩.
- **Mid-circuit measurement.** The ancilla is measured after every pulse, and a failure aborts the attempt.
- **Design.** Built on Hs = (H − E0)/W with scaled gap g = Δ/W:
  - pseudo-spectrum {0} ∪ [g, 1];
  - total time Σt_i = T = π/g, each t_i ≤ T/3;
  - SLSQP from halving times, with m = 4–12 pulses chosen by design cost;
  - pulses applied shortest first;
  - the block of m pulses can be repeated R = 1–4 times.
- **Trotter.** k steps on the longest pulse, and n_i = ceil(t_i k / t_max) on the others. The designed times are kept exactly.
- **Selection rule** (the same three conditions as QETU). Choose the cheapest (design, R, k) with 1 − F ≤ ε that passes all of:
  - at k Trotter steps;
  - at the next finer k;
  - with the exact, untrotterised filter. This is the analogue of QETU's d ≥ exact-signal order. Without it, Trotter bias passed designs whose exact filter fails, in 32 of 108 cases and by up to 20x.
- **Costs.** CNOT per attempt is Σ over pulses of the transpiled CNOT for n_i steps.
  - Early abort gives the expected CNOT when the attempt stops at the first failed measurement.
  - Per success = per attempt / p.
  - H-time is Σ t_i / W per attempt (units 1/J1), plus its early-abort expectation.
  - The CSV also has the measurements per attempt (m·R).

## Checks (`check.py`)
- **Circuit vs simulator.** The circuit and the fast simulator agree to 1e-15.
- **Filter convergence.** max |amplitude − ∏cos| over the 64 eigenstates falls at second order: at δ = 0 (v3) it is 2.0e-1 at k = 1, 1.9e-2 at k = 4, 1.2e-3 at k = 16, and 8.0e-5 at k = 64.

## Results (`out/qpf.csv`; ratio = QETU / QPF, so above 1 means QPF is cheaper)
γ = 0.5, full-attempt accounting:

| global gap | ε | design | pulses × R | Trotter steps | CNOT / attempt | p | CNOT / success (early abort) | H-time / success |
|--|--|--|--|--|--|--|--|--|
| 0.14 | 1e-2 | v4 | 8 × 2 | 42 | 5 880 | 0.37 | 15 800 (8 400) | 122 |
| 0.14 | 1e-4 | v4 | 8 × 4 | 156 | 21 900 | 0.48 | 45 400 (24 500) | 190 |
| 0.49 | 1e-2 | v3 | 6 × 1 | 8 | 1 140 | 0.43 | 2 680 (1 850) | 15.1 |
| 0.49 | 1e-4 | v4 | 5 × 4 | 56 | 7 820 | 0.50 | 15 700 (8 700) | 51.6 |
| 1.42 | 1e-2 | v3 | 5 × 1 | 5 | 720 | 0.45 | 1 600 (1 230) | 4.9 |
| 1.42 | 1e-4 | v3 | 5 × 2 | 16 | 2 270 | 0.40 | 5 640 (3 280) | 11.0 |

Medians over all 54 points:

| QETU / QPF | full attempt | QPF with early abort |
|--|--|--|
| CNOT per success | 1.16 | 2.15 |
| H-time per success | 0.60 | 1.17 |

- **CNOTs: QPF is cheaper.** Its long pulses run on coarse Trotter steps, about 2–4 Hs-units of time per step. A QETU query is fixed at τ = 1.47 per step, so QETU cannot go below one step per query.
  - The QPF advantage grows with early abort, most at low overlap (γ = 0.1: 4.9x).
  - It shrinks at small gaps and tight ε, where QPF needs R = 4 repetitions. At gap 0.14 and ε = 1e-4, QETU is cheaper in full-attempt accounting (0.55).
- **H-time: QETU is shorter**, at 0.4–0.9x of full-attempt QPF and shortest at small gaps.
  - The QPF design spends T = π/g per block, and the block is often repeated.
  - With early abort the two are about even (median 1.17).
- **Success probability.** v3 phases cost some probability, since p is limited by ∏cos²δ_i ≥ 0.9 per block. That is why v4 wins at tight ε, where R is large.

## Not included
- **The J² ladder**, deliberately (kept even with QETU).
- **Trial-state preparation** is not counted.
- **Early-abort selection.** The selection is re-optimised separately for full and early-abort accounting (`accounting` column).
