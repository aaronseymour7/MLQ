# Referee report: vanilla QETU (PROJECT/QSP + PROJECT/QETU, N = 6)

An independent reviewer (a separate Claude agent) read the code against these sources:
- Dong, Lin, Tong, arXiv:2204.05955 (Thm 1, Sec. VI, Eqs. 6, 11–13, Cor. 17);
- the pyqsp conventions (Martyn et al. arXiv:2105.02859; Dong, Lin, Ni, Wang symmetric QSP, arXiv:2002.11649 and 2307.12468).

It recomputed everything independently: dense numpy/scipy, its own Pauli matrices, its own Wx products, and its own Strang step with an exact expm per term.

Kane's τ_max is deliberately not used ("vanilla"). **Verdict: approved with minor fixes**, all documentation and interpretation, all applied. No numerical errors were found.

| | Item | Verdict | How it was checked |
|--|--|--|--|
| a | Hamiltonian; sector E0, W, gap | matches | The Pauli form equals the matrix to 0.0. Full-space and S^z = 0 E0, Emax and gap agree to 1e-14 (SU(2), even N). The H_eff ground state has S^z leakage of 1e-16. |
| b | Mapping θ = (π−2η)Hs + η, x = cos(θ/2), η = 0.1, τ = (π−2η)/2 | matches | DLT Eq. 6. |
| c | Filter: Eq. 11 LP, c = 0.999, even, σ's | matches | Note: the pass band is a single point (exact-oracle setting), which is sensitive to errors in E0. |
| d | Phases (pyqsp sym_qsp), −π/4 end shift, \|+i⟩ prep/readout | matches | At d = 20, 50, 96: \|Im P − F\| ≤ 1e-14, \|Im Q\| ≤ 3e-15, and the post-selected amplitude matches F to 1e-14. This is equivalent to DLT's Re-convention in a rotated frame. |
| e | Control-free query; d queries, d + 1 phases | matches | exp(iτHs⊗Z_a) = \|0⟩⟨0\|U + \|1⟩⟨1\|U†, the same unitary as DLT's cU/cU† or K-conjugation. The citation was reworded: Z_a-coupled rotations rather than Cor. 17's K-conjugation. |
| f | Trotter: Strang gives exact QETU on H_eff | matches; explanation fixed | Fidelity floor 6.4e-6 at n = 1. It falls as **1/n⁴**; the README had said 1/n². Trotter error also widens the gap by 0.2–2.6% and drops p by up to 3%, a favourable bias at n = 1. |
| g | Costs: 27 terms, 144 CNOT/query, plain 48, `.control()` 192, H-time d·τ/W | matches | All reproduced. Not counted: trial-state preparation. No cross-query gate merging, so the count is conservative. |
| h | CSV spot-check (18 rows), README claims | matches | p and infidelity agree to all printed digits. "n = 1 everywhere" and "d = d0 everywhere" hold for all 54 rows. |
| i | Scaling and setting | consistent | d ∝ (W/Δ) log(1/ε), as in DLT. Global gap with an exact E0/W oracle, as in DLT's benchmarks. "d = d0" holds because the scan floors d at d0; without the floor, Trotter bias would pass a smaller d in 11 of 54 cases. The floor is kept and documented. |

## Fixes applied (README)
1. Fidelity floor: 1/n⁴ (amplitude error 1/n²). Added the n = 1 spectrum shift (wider gap, lower p) and noted that the bias is not guaranteed.
2. Documented that d ≥ d0 is a floor imposed by the scan, and why it is kept.
3. The query formula now matches the code, exp(+iτHs⊗Z_a)·exp(+iη/2 Z_a). The citation is now DLT Sec. VI rather than Cor. 17.
4. Added notes on the single-point pass band and the uncounted costs.
