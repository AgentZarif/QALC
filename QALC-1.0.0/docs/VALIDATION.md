# QALC validation record

## Release 0.8.3

The 0.8.3 unified suite contains **126 passing tests**: the 57 Stage 1–7 regression/acceptance tests, 18 Hamiltonian-core tests, 19 geometry/model-building tests, 15 basis/block-model tests, and 17 physical-operator tests. New checks cover the electron Zeeman Pauli block, orbital-resolved spin pairs, Rashba link signs and time-reversal symmetry, intrinsic-SOC chirality and time-reversal symmetry, Peierls line-integral phases, the symmetric-gauge square-plaquette flux, unitary equivalence under a pure-gauge vector potential, and the SI-scale electron flux phase for a nanometre-square plaquette.

The Peierls gauge-covariance test is an independent matrix-level covariance check; the plaquette test verifies the loop phase against the analytic uniform-field flux. These tests do not establish a particular materials parameterization or infer intrinsic-SOC chirality from an arbitrary graph. The clean-extraction test, embedded manifest check, three clean-extraction quickstarts, isolated-wheel check, and numerical summary are recorded in `reports/` and `data/qalc_0.8.3_validation.json`.


## Release 0.8.2

The 0.8.2 unified suite contains **109 passing tests**: 57 Stage 1–7 regression/acceptance tests, 18 Hamiltonian-core tests, 19 geometry/model-building tests, and 15 basis/block-model tests. The new basis tests cover site-major index/decode round trips, spinful and orbital×spin basis definitions, spin-operator Hermiticity and the SU(2) commutator, onsite block assembly, edge-dependent hopping blocks, adjoint reverse couplings, an analytical spinful-chain spectrum, and orbital mixing.

The basis convention is site-major: `global_index = site * n_internal + internal_index`. Basis labels and spin-pair declarations are explicit. The block builder constructs a one-particle matrix; it does not implement many-body Fock space, interactions, BdG pairing, or spin-orbit terms automatically.

The 0.8.2 test log is `reports/qalc_0.8.2_unified_test_run.log`; numerical summary data is `data/qalc_0.8.2_validation.json`. The release ZIP was extracted into a separate directory, where all 109 tests, the basis quickstart, compileall, and the embedded SHA-256 manifest check passed. The wheel was separately installed into a target directory and exercised outside the source tree.

## Release 0.8.1

The 0.8.1 unified suite contained **94 passing tests**: 57 Stage 1–7 regression/acceptance tests, 18 Hamiltonian-core tests, and 19 geometry/model-building tests. It covered finite graph validation, defensive geometry accessors, rectangular 1D–3D lattices, periodic boundaries, open/periodic chain and square-lattice spectra against analytical formulas, complex oriented hopping amplitudes, per-site onsite energies, and sparse coordinate operators. The final source ZIP was extracted independently; all 94 tests, its graph-model quickstart, compileall, and the embedded SHA-256 manifest check passed.

## Release 0.8.0

The 0.8.0 unified suite contained **75 passing tests**: the 57 Stage 1–7 regression/acceptance tests plus 18 Hamiltonian-core tests. Its checks covered sparse matrix composition, coefficient handling, defensive copies, Hermiticity and overlap audits, positive-definiteness rejection for small overlap matrices, generalized eigenpairs, an independent overlap-whitening cross-check, sparse generalized `eigsh`, shift-invert targeting, residuals, dense-fallback memory guards, and compatibility with the analytic periodic-chain spectrum.

## Validation principles

- Analytical solutions are used for small benchmark systems whenever available.
- Independent formulations are preferred over testing a function only against itself.
- A passing test establishes only the tested software property.
- Tests do not prove physical model validity or scientific novelty.
- Large numerical calculations must report applicability, convergence, and resource limitations.
- GitHub Actions configuration is present, but remote CI results must be checked separately.
