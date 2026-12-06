# QALC staged development history

This release consolidates the staged build. Each stage had a separate implementation/review cycle. The obsolete internal build prompt is intentionally excluded from the public repository.

| Stage | Scope | Release status |
|---|---|---|
| 1 | Core state contracts, symbolic verifier, orchestrator and sentinel | Implemented and tested against diagonal analytic reference |
| 2 | Sparse tight-binding Hamiltonian and position operators | Implemented; periodic-chain dispersion benchmark included |
| 3 | Cayley/Crank–Nicolson propagation | Implemented; norm, energy, exact-evolution and long-run tests included |
| 4 | Bott index, local Chern markers, spectral localizer | Implemented and benchmarked on 2D QWZ/Haldane models; signed convention amendment included |
| 5 | Rashba, Kane–Mele and Haldane-type spinful models | Implemented; symmetry and spin-Bott cases included |
| 6 | Mackay geometry, 3D Peierls sweeps, radial metrics, surface spin-texture topology | Partially complete: the full 3D bulk invariant remains undefined; the outer-surface spinor line-bundle invariant is separately implemented |
| 7 | Figures, local API, consolidated test suite | Implemented; validation record reports 57 passing tests |
| 8 | Focused scientific novelty audit | Completed as a literature audit; no first-in-literature claim established |
| 9 | Composable sparse Hamiltonian core and generalized eigenproblems | Implemented in 0.8.0; 16 focused tests added; still a matrix-level interface rather than a universal physical-model language |

## Scientific gate notes

- Stage 4 required an explicit signed convention amendment. The chosen Bott commutator ordering, spectral-localizer orientation, and Berry-curvature convention are documented in `../STAGE4_SIGN_CONVENTION_AMENDMENT.md`.
- Stage 5's requested total Chern ±1 benchmark uses a spin-selective Haldane construction with an empty spectator sector. A spin-degenerate pair of Haldane copies contributes total Chern ±2.
- The original Mackay cluster is a finite 3D graph. The 2D Bott/local-Chern/localizer stack is not applied to it; its corresponding bulk invariant remains `UNDEFINED`.
- The outer-surface spinor-line-bundle integer is the degree/Chern number of an imposed spin texture on the triangulated sphere. It is not a full 3D occupied-band Chern number or a measured Hall response.
- The radial-localization sweep quantifies the finite cluster's near-Fermi subspace but does not establish robust topological surface localization in the larger reference clusters.

| 10 | Finite graph geometry and single-orbital lattice model builders | Implemented in 0.8.1; simple graph/rectangular lattice abstractions, onsite and complex hopping terms; 19 focused tests |
| 11 | Site/internal basis and block graph Hamiltonians | Implemented in 0.8.2; multi-state site basis, orbital×spin labels, local spin operators and block hopping; 15 focused tests |

| 12 | Basis-aware Zeeman, Rashba, intrinsic SOC, and Peierls link operators | Implemented in 0.8.3; 15 focused analytical, symmetry, flux, and gauge-covariance tests |

| 13 | Static spinful BdG pairing foundations | Implemented in 0.8.6; onsite/bond singlet and bond triplet pairing, Nambu-space time-reversal checks, and analytical finite-matrix benchmarks; 11 new focused tests |

| 14 | 2D chiral p-wave BdG topology | Implemented in 0.8.7; bulk FHS Chern, periodic BdG Bott, open-flake local marker and subgap edge-weight checks, seeded scalar disorder sweeps; 19 new tests |


| 15 | Class-D Pfaffian parity, boundary-twist spectral scan, finite-size Bott and disorder/IPR scaling | Implemented in 0.9.0; 18 focused tests; 120 critical-window samples across L=6,8,10,12 and three disorder strengths |





## Stage 12 — Quasi-1D transfer-matrix localization (QALC 0.9.2)

Added a block-tridiagonal strip representation and QR-stabilized Lyapunov-exponent calculation for the chiral p-wave BdG model. A width-one analytic Kitaev-chain benchmark validates the exponent, while clean/disordered strip blocks are compared directly with the finite 2D Hamiltonian after basis permutation. Outputs include localization lengths and normalized `xi_M/M` summaries across widths and matched-seed disorder profiles. This is a quasi-1D localization diagnostic only.

## Stages 13–20 — class-D scattering, disorder, and Anderson reduction

| Stage | Scope | Release status |
|---|---|---|
| 13 | Two-lead class-D scattering and conditional reflection parity | Implemented in 0.9.3; reflection parity remains undefined when transmission prevents a unitary reflection block |
| 14 | One-dimensional Kitaev-chain reflection benchmark | Implemented in 0.9.4; clean analytic cases and finite-chain diagnostics |
| 15 | Reflection, PBC/APBC Pfaffian switch, and signed Majorana recurrence | Implemented in 0.9.5; undefined cases preserved |
| 16 | Finite-size disorder scaling at zero chemical potential | Implemented in 0.9.6; finite-size and seed-bootstrap estimates |
| 17 | Focused zero-chemical-potential disorder-collapse study | Implemented in 0.9.7; nested lengths and split seed-bank checks |
| 18 | Matched-variance iid and correlated disorder ensembles | Implemented in 0.9.8; finite-size crossing comparisons |
| 19 | Riccati/projective recurrence cross-check | Implemented in 0.9.9; seven disorder models |
| 20 | Exact Kitaev–Anderson reduction and weak-disorder Born benchmark | Implemented in 0.10.0; 32,256 raw samples, with a separately documented independent audit in the 1.0.0 release |

Stage 20 validates established theory in selected generic-energy regimes. The transfer-matrix mapping and Born/Thouless expression are prior art; no new localization law or topological invariant is claimed.
