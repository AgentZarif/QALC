# QALC 0.9.2 — Quasi-1D transfer-matrix localization

## Release objective

Version 0.9.2 adds a QR-stabilized transfer-matrix engine for the existing spinless square-lattice chiral `p_x + i p_y` BdG model. It is intended to complement the finite-size Bott, spectral-gap, boundary-twist, IPR, and ensemble-statistics diagnostics introduced in 0.8.7–0.9.1.

## New implementation

- `qalc_transfer_matrix.py` constructs the open-transverse strip's column blocks in a column-local particle/hole Nambu ordering.
- It forms the transfer matrix by solving against the longitudinal hopping/pairing block; it does not explicitly invert that block.
- It estimates the full Lyapunov spectrum using QR stabilization after every longitudinal slice.
- It reports the smallest positive zero-energy Lyapunov exponent, quasi-1D localization length `xi_M = 1/gamma_min`, normalized length `xi_M/M`, and exponent-pairing residual.
- It accepts either a seeded random disorder sequence or an explicit disorder profile.
- The ensemble driver uses common per-seed disorder fields, shared across transverse-width prefixes and disorder-amplitude rescalings.
- `stage12_transfer_matrix.py` produces realization-level and group-summary CSV files, JSON records, and three figures.

## Independent validation

The block-tridiagonal representation was compared against the existing finite 2D BdG Hamiltonian after a column-local basis permutation. The clean and disordered reconstruction residuals are zero in the included tests. In the width-one, `mu=0`, `t=1`, `Delta=0.5` Kitaev-chain limit, the Lyapunov exponent matches the analytic value `0.5*log(3)` to about `1.1e-15`.

The Stage 12 demonstration uses widths 1, 2, 3, and 4; five disorder amplitudes from 0 to 2; and three seeds, giving 60 realizations in 20 width/disorder groups. The retained run uses 1,500 production slices and 200 burn-in slices per realization. A separate M=4 convergence probe adds 27 calculations across 1,500, 3,000, and 6,000 production slices for W=0, 0.5, and 1.0. The clean M=4 strip has a small sampled positive-energy gap near 0.01549 at the chosen mu=-1.5, explaining why very long localization lengths and large seed-to-seed fluctuations can appear. The maximum observed zero-energy Lyapunov exponent-pairing residual in the release run is approximately 5.57e-4. In the M=4 convergence probe, W=0.5 estimates move toward a narrower range as length increases, while W=1.0 remains visibly length- and seed-sensitive. Convergence is therefore not established in all parameter regimes. These are convergence and finite-width diagnostics, not a high-precision 2D scaling study.

## Validation status

- 223/223 unified tests pass (210 prior tests plus 13 new transfer-matrix tests).
- Full ZIP and source distribution are re-extracted and retested.
- Wheel installation and API/module smoke checks pass.
- Stage 12 realization data, convergence data, clean-strip gaps, and all three figures reproduce from the included driver.
- Internal and external SHA-256 checks are provided with the release.

## Scientific limitations

The transfer-matrix result is quasi-1D and applies to finite transverse width. The width-one benchmark is a one-dimensional Kitaev chain, not a 2D topological material. `xi_M/M` values from four small widths and three seeds must not be interpreted as a 2D thermodynamic limit or as a demonstrated mobility gap. The chosen transfer representation is singular at `|t|=|Delta|`; QALC rejects that parameter surface, which is a representation limitation rather than a phase transition. No new phase or universal critical point is claimed.
