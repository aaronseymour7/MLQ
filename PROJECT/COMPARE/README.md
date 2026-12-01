# COMPARE: one notebook, QPF vs QETU

`compare.ipynb` has five cells:
1. **Hamiltonian:** N, J1, J2, δ, and ED.
2. **Trial state:** Néel by default. Reports the trial energy, its error against ED, and the ground-state overlap.
3. **QPF:** three designs on the global gap: the authors' v3 (times + phases) and v4 (times only), and v5. v5 minimises the worst leaked level (minimax), has no per-pulse cap, and keeps the best of T = c·π/Δ for c = 1, 1.5, 2. Its optimizer is in `QPF/design.py` (`design_v5`).
4. **QETU:** first the QSP step (Chebyshev order d, phases, and the filter plotted with the eigenvalues), then the Trotterised circuit.
5. **Comparison:** a table of p, infidelity, energy error vs ED, CNOT per attempt and per success (QPF also with early abort), and H-time.

The methods are imported from `../QSP`, `../QETU` and `../QPF`. `compare_lib.py` only adds the glue: a Hamiltonian for any N, ED, the Néel state, and the selection loops, which follow the same rules as the scans.

**Default run** (N = 6, δ = 0, ε = 1e-3, Néel, overlap 0.18):
- QPF: CNOT per success 17 400 (5 000 with early abort), H-time per success 98.
- QETU: d = 32, CNOT per success 26 400, H-time per success 71.

Cell 0 installs anything missing (including pyqsp, whose pip build is broken) into the notebook's own Python, so a fresh clone runs as is. Run it with `jupyter nbconvert --to notebook --execute compare.ipynb`, in about 15 s. N ≤ 8 is practical.
