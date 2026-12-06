# QALC 0.8.6 release report

## Added

- Generalized `NambuBasis` so any `SiteBasis` electron space can be doubled into particle-first Nambu order.
- Added onsite spin-singlet pairing with scalar or site-dependent complex amplitudes.
- Added bond spin-singlet pairing using even spatial parity and antisymmetric spin structure.
- Added bond spin-triplet pairing using `(d·sigma) i sigma_y` and an antisymmetric oriented-bond amplitude.
- Added `site_basis_bdg_hamiltonian` for dimension-checked normal/pairing assembly.
- Added Nambu-space time-reversal operator construction and a relative time-reversal residual.
- Added `examples/spinful_bdg_quickstart.py` and the standalone `spinful_bdg_validation.py` record generator.

## Mathematical constraints

All pairing constructors are tested against the fermionic antisymmetry requirement `Delta.T = -Delta`. The triplet spin matrix is symmetric, so the bond/orbital factor must be antisymmetric. This release provides bond-odd triplet pairing; it does not provide an onsite odd-parity triplet term. The complex `d`-vector is caller-specified and is not inferred from geometry.

## Validation

- Unified suite: **162 passed, 0 failed, 0 errors**.
- Focused BdG suite: **30 passed**.
- Standalone spinful BdG validation: all 12 numerical acceptance checks passed.
- The isolated one-site singlet model with `xi=-0.6` and `Delta=0.8` has computed eigenvalues `[-1,-1,+1,+1]`, matching the analytic result exactly at displayed precision.
- The tested real singlet pairing is time-reversal invariant; the tested real triplet `d`-vector breaks time reversal; the tested imaginary triplet `d`-vector preserves it under the declared convention.
- The existing spinless Kitaev-chain validation and all previous QALC regression tests remain passing.
- Wheel: built, installed into an isolated target directory, and smoke-tested from outside the source tree.
- Source distribution: independently extracted; its complete 162-test suite and spinful validation passed.
- Full ZIP: independently extracted and its complete test suite, quickstart, and validation scripts are checked as part of the final release verification.

## Scope limitations

This is a static finite-dimensional BdG matrix layer. It does not solve a self-consistent gap equation, include many-body interactions, infer crystal-space-group symmetries, compute a general topological invariant for spinful superconductors, or assign Altland–Zirnbauer classes automatically. The tests establish correctness of the implemented matrix conventions and selected benchmarks, not a new materials-level discovery.
