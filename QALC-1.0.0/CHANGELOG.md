## 2.0.0 development — independent TBmodels cross-reader validation (2026-12-11)

- Add `test_tbmodels_live.py` and a dedicated CI job pinned to TBmodels 1.4.3. TBmodels remains an optional test dependency and is not added to QALC runtime requirements or the stable package extras.
- Compare QALC and TBmodels complex Bloch Hamiltonians and eigenvalues at six generic k-points for each of two Git-blob-pinned Wannier90 inputs: an 8-orbital silicon HR model and a 56-Wannier-function spin-orbit-coupled CrI3 HR+WSVEC model.
- Silicon maximum absolute matrix and eigenvalue differences are `4.4409111567e-15` eV and `7.1054273576e-15` eV. CrI3 maximum absolute matrix and eigenvalue differences are `3.55271370824e-15` eV and `1.24344978758e-14` eV. Both independent-reader tests passed.
- The TBmodels-only job uses Python 3.11 and NumPy 1.x as a compatibility environment for this pinned third-party release; it does not constrain QALC's supported NumPy range.
- These are cross-reader consistency tests on the same Wannier90 source files, not independent DFT or experimental accuracy benchmarks.
## 2.0.0 development — standard matrix export (2026-12-11)

- Add `qalc export` for dense NumPy H/S NPZ, SciPy CSR sparse NPZ H/optional-S files, and Matrix Market coordinate H/optional-S files.
- Keep generalized eigenproblems intact: separate-file formats require an explicit S output path rather than silently discarding the overlap matrix. Dense export uses a configurable pre-allocation byte budget.
- Add optional JSON provenance sidecars that retain source metadata and explicitly enumerate auxiliary arrays not included in generic matrix export. Source-model snapshots and observables remain in the original `.qalc` bundle.
- Add round-trip tests for dense, sparse and Matrix Market H/S export/re-import, provenance sidecars, overlap-loss prevention and dense-memory guards. Complex Hermitian H and positive-definite S are tested for dense NPZ, sparse NPZ and Matrix Market paths.
- All twelve jobs passed in the latest branch-head [GitHub Actions run 48807700564](https://github.com/AgentZarif/QALC/actions/runs/48807700564): 386 tests on each Python 3.10–3.13 job, all live upstream provider checks, package build, and Ubuntu/Windows/macOS export portability round trips. The regression fixtures cover complex Hermitian H and positive-definite complex S through dense NPZ, sparse NPZ and Matrix Market paths.

## 2.0.0 development — Matrix Market and sparse matrix interchange (2026-12-10)

- Add `--matrix-format scipy_sparse_npz` for SciPy CSR/CSC Hamiltonian files and an optional separate overlap file through `--overlap-input`. Preflight exact archive members, duplicate/unexpected entries and expanded-size limits before SciPy loads the data.
- Add `--matrix-format matrix_market` for square coordinate-format H and optional S files. Preflight the Matrix Market banner, field/symmetry declaration, square dimensions, per-file byte cap and conservative declared-entry budget before parsing; dense array-format files are rejected.
- Preserve the dense NumPy H/S NPZ path as the default. All import formats use the same QALC matrix validation, Hermiticity checks and generalized-eigenproblem representation.
- Add runnable SciPy sparse NPZ and Matrix Market H/S quickstarts, plus regression tests for generalized and H-only sparse imports, archive/file-size guards, unsupported Matrix Market array format and end-to-end import/evaluate bundles.
- Extend each Ubuntu, Windows and macOS package-portability job to build/install both wheel and source distributions and round-trip dense NPZ, SciPy sparse NPZ and Matrix Market H/S through `qalc import` and `qalc evaluate`.
- All twelve jobs passed in [GitHub Actions run 48473088743](https://github.com/AgentZarif/QALC/actions/runs/48473088743): Python 3.10–3.13 each passed 383 tests (15 optional skips), all live provider/reference checks, Linux package build, and all three platform portability jobs.
- Package version remains 1.0.0 and `.qalc` schema remains version 2; this is a QALC 2.0 development milestone, not a 2.0 release.
## 2.0.0 development — SciPy sparse NPZ matrix import (2026-12-09)

- Add `--matrix-format scipy_sparse_npz` for importing SciPy CSR/CSC Hamiltonian files through the generic matrix provider.
- Add optional `--overlap-input` to import a separate sparse CSR/CSC overlap matrix S; dense NumPy H/S NPZ remains the default and unchanged.
- Preflight sparse NPZ ZIP members before SciPy loads the archive: require exactly `format.npy`, `shape.npy`, `data.npy`, `indices.npy` and `indptr.npy`, reject duplicate/extra members, and enforce the configured expanded-size budget on each H/S archive.
- Add tests for CSR H + CSC S generalized-eigenproblem import, sparse archive member rejection and expanded-size rejection.
- In run [48335403482](https://github.com/AgentZarif/QALC/actions/runs/48335403482), all four Python versions passed 377 tests (15 optional skips); live Kwant/PythTB/Wannier90/WannierBerri, package-build, and Ubuntu/Windows portability jobs passed. The macOS portability job was still queued when this record was written.
## 2.0.0 development — cross-platform packaging validation (2026-12-09)

- Add a dedicated package-portability matrix on `ubuntu-latest`, `windows-latest` and `macos-latest`.
- On each OS, build wheel and source distributions, install the wheel and source archive, check installed CLI/imports outside the source tree, and run an end-to-end dense-matrix `.npz` → `.qalc` → `qalc evaluate` round trip.
- Extend the existing Linux package smoke test to include `qalc evaluate --help` for both wheel and source installs.
- All twelve jobs passed in [GitHub Actions run 48331891491](https://github.com/AgentZarif/QALC/actions/runs/48331891491): the 374-test Python 3.10–3.13 matrix (15 optional skips), live Kwant/PythTB/Wannier90/WannierBerri integrations, existing Linux package-build check, and all three OS portability jobs.
- Cross-platform package installation is now validated on the hosted runner matrix; this does not replace future tagged-release testing across independently selected environments. Package version remains 1.0.0 and `.qalc` schema version 2.
## 2.0.0 development — CLI evaluation of saved external models (2026-12-09)

- Add `qalc evaluate bundle.qalc` to compute selected eigenpairs from the stored finite matrix, including generalized H/S bundles.
- Add `--k-point` evaluation for reconstructable Wannier90 HR/combined-TB and PythTB bundles; evaluate the source model at a new reduced-coordinate point instead of reusing the one matrix stored at import.
- Report source unit declaration and basis order, matrix Hermiticity residual, eigensolver method, selected eigenvalues, eigenpair residuals and orthogonality residual. Combined-TB evaluation also reports the three Cartesian position-operator component norms.
- Reject k-point requests for finite-only providers; retain matrix-only evaluation when no new k-point is requested. This keeps missing source-model capability explicit.
- Regression tests cover a new Wannier90 k-point, combined-TB position operators after bundle load, PythTB live CLI evaluation, generalized H/S solving, and unsupported k-point rejection.
- All nine jobs passed in [GitHub Actions run 48329861781](https://github.com/AgentZarif/QALC/actions/runs/48329861781): 374 tests on each Python version (15 optional skips), live Kwant, PythTB, Wannier90, WannierBerri and source/wheel packaging. Package version remains 1.0.0; `.qalc` schema remains version 2.
## 2.0.0 development — Wannier90 real-space source reconstruction (2026-12-08)

- Preserve numeric Wannier90 HR hopping blocks, R vectors and degeneracy weights in typed `.qalc` auxiliary arrays; preserve per-element WSVEC shift vectors/counts when active, and retain the already-applied-weight distinction.
- Add `reconstruct_wannier90_hr(imported)` to restore a numeric HR source model and verify the originally imported Bloch matrix; the restored model can evaluate additional reduced-coordinate k-points.
- Add `reconstruct_wannier90_tb(imported)` to restore combined HR/TB models, including lattice vectors and all three position-operator components, with consistency checks between Hamiltonian and position R/WSVEC data.
- Enforce the existing WSVEC per-element (8) and total (1,000,000) shift budgets during reconstruction; reject orphan or inconsistent TB position WSVEC arrays.
- Add regressions for HR reconstruction, active/pre-applied WSVEC, combined-TB reconstruction, new-k interpolation, and bundle round-trip reconstruction.
- The latest workflow run [48074206706](https://github.com/AgentZarif/QALC/actions/runs/48074206706) has passed the Python 3.10–3.13 matrix (371 tests, 15 optional skips), live Kwant/PythTB/WannierBerri and package-build jobs; the pinned live Wannier90 job remains in progress at the time of this record. Package version remains 1.0.0 and `.qalc` schema remains version 2.
## 2.0.0 development — finite Kwant graph reconstruction (2026-12-08)

- Preserve public Cartesian positions for finalized Kwant sites in checksummed `.qalc` auxiliary arrays, alongside the imported Hamiltonian and per-site orbital counts.
- Add `reconstruct_kwant_system(imported)` to rebuild a generic finite-region Kwant graph from numeric onsite/hopping matrix blocks and site positions, then verify its matrix against the saved QALC Hamiltonian.
- Support nonuniform per-site orbital counts. Retain source family names, tag representations and lead count as provenance; do not claim to reconstruct original site families, lattice primitive vectors, translational symmetries, attached leads or user functions.
- Keep matrix-only fallback when public site geometry is unavailable. Add live tests for finite chain, CLI bundle reconstruction, multi-orbital sites and a mixed 1/2-orbital model.
- All nine jobs passed in [GitHub Actions run 48071498788](https://github.com/AgentZarif/QALC/actions/runs/48071498788): 368 tests on each Python version (15 optional skips on Python 3.13), four live Kwant tests, seven live PythTB tests, Wannier90, WannierBerri and package-build validation. Package version remains 1.0.0; `.qalc` schema remains version 2.
## 2.0.0 development — PythTB numeric source-model snapshots (2026-12-08)

- Preserve PythTB 2.x numeric onsite energies, hopping amplitudes, orbital pairs, full-dimensional lattice displacement vectors, and unit-cell lattice/basis metadata in checksummed `.qalc` auxiliary arrays and JSON metadata.
- Materialize parameterized models through `TBModel.with_parameters(**params)` before snapshotting; callable definitions and Python source are intentionally not serialized.
- Preserve the public `assume_position_operator_diagonal` flag so reconstruction does not silently switch the model's declared position-operator approximation.
- Add `reconstruct_pythtb_model(imported)` to rebuild the numeric Hamiltonian model and verify the selected matrix against the stored QALC matrix; incomplete source APIs retain an explicit matrix-only fallback.
- Add live regressions for periodic, finite, mixed open/periodic, spinful, parameterized, CLI-bundle and position-assumption reconstruction.
- All nine jobs passed in [GitHub Actions run 48068403648](https://github.com/AgentZarif/QALC/actions/runs/48068403648); Python 3.13 ran 366 tests (14 optional skips), and the dedicated live PythTB job passed all seven methods. The package remains version 1.0.0 and the `.qalc` schema remains version 2.
# Changelog

## 2.0.0 development — real combined-TB WSVEC position validation

- Add a pinned external combined Wannier90 TB+WSVEC file pair from mathunje/sbewh (commit 0f40ca05262372d1fee0851c3c9e9e9518d64f2e; Git blobs 195bc6a65f77b7ae9d0024e069144558d5675b50 and 560bd9d0d9333ff6af4a6fce3eb03d743e2cee70).
- Compare QALC folded-grid interpolation against a separate expanded R+T Fourier sum for H and all three position components at 7 k-points: maximum differences 8.88224096745e-16 eV, 9.11891567444e-16 Angstrom (raw position), and 8.881784197e-16 Angstrom (Hermitian-projected position).
- Add a derived write_ndegen_applied=true expanded-TB regression to prove that the informational WSVEC map is not applied twice; maximum H and raw-position differences across 4 k-points are 8.8906901101e-16 eV and 8.881784197e-16 Angstrom. The real WSVEC bundle round trip also passes.
- All nine jobs passed in [GitHub Actions run 47858334039](https://github.com/AgentZarif/QALC/actions/runs/47858334039); Python 3.13 ran 362 tests (10 skipped), and the live Wannier90 job passed the three new TB+WSVEC tests.

## 2.0.0 development — Hermitian Bloch position operators and Fe/Te cross-checks

- Change `Wannier90TB.position_operator_bloch(k)` to return the Hermitian projection of each Cartesian Bloch position matrix by default, matching WannierBerri's AA interpolation. Pass `hermitian=False` to inspect the direct raw Fourier sum; stored real-space matrices and bundle auxiliary arrays remain unchanged. Add `wannier_centers_cart_angstrom()` and the opt-in `convention_ii_to_i=True` conversion to match WannierBerri's default convention-I gauge.
- Add strict boolean validation for the projection option and a synthetic regression test proving the default projection and raw opt-out behave as specified.
- Extend the pinned real Fe comparison to all three position-operator components: real-space matrices match at printed precision, raw Bloch matrices agree within 5.55111773712e-16 Angstrom, and Hermitian-projected matrices agree within 5.55111512313e-16 Angstrom across 37 k-points. The raw convention-II sum can have a 0.138875428406 Angstrom anti-Hermitian residual; the default projected result has zero residual.
- Add a second live position-operator comparison using the pinned Te model (24 Wannier functions, 195 R vectors and 37 path points): real-space matrices match at printed precision; raw and Hermitian-projected Bloch matrices agree within 5.3291e-15 Angstrom; inferred centres match at printed precision; and convention-I matrices agree within 2.7756e-15 Angstrom. The raw Te convention-II sum has an anti-Hermitian residual up to 0.805682698403 Angstrom.
- Cross-check the same spinor-enabled Te model's Hamiltonian interpolation against WannierBerri: the weighted real-space hopping matrices match at printed precision, Bloch matrices differ by at most 9.76998110138e-15 eV, and 24 band energies differ by at most 1.86517468137e-14 eV across 37 points.
- Add a real-material Te `.qalc` bundle round-trip test covering the Hamiltonian, lattice metadata, 195 R vectors and full `(195, 3, 24, 24)` complex position array. The uncompressed position array is 5,391,360 bytes; the resulting bundle is 5,101,877 bytes.
- All nine jobs passed in [GitHub Actions run 47851591422](https://github.com/AgentZarif/QALC/actions/runs/47851591422). Python 3.13 passed 362 tests (10 optional checks skipped); the dedicated WannierBerri job passed Fe/Te spectra and Fe/Te position checks plus the real Te bundle round trip, and the source/wheel checks verified 326 and 45 entries, respectively.


## 2.0.0 development — independent Fe spectral cross-check

- Add an optional live CI comparison against WannierBerri 26.11 using the checksum-pinned real-material Fe `Fe_tb.dat` and its matching `Fe.win` from the same upstream tutorial directory.
- Compare all 18 raw bands at 37 points sampled from the exact Wannier90 path; the maximum QALC–WannierBerri eigenvalue difference is 6.03961325396e-14 eV. The weighted real-space hoppings and directly interpolated Bloch matrices match at printed precision, with a maximum raw Hermiticity residual of 7.1607233461e-15 eV.
- Account for WannierBerri's default near-degeneracy grouping (1e-4 eV) by setting `Energy(degen_thresh=0)` for the raw eigenvalue check; report the default group-average shift separately instead of mistaking it for a solver mismatch.
- Keep WannierBerri and Numba isolated to the dedicated optional integration job; neither becomes a QALC runtime dependency.
- All nine CI jobs passed in [GitHub Actions run 47802071881](https://github.com/AgentZarif/QALC/actions/runs/47802071881); Python 3.13 passed 361 tests (10 optional checks skipped in the dependency-light matrix), and the wheel/sdist packaging checks passed.

## 2.0.0 development — Wannier90 combined TB and QALC bundle v2

- Add strict parsing of Wannier90 `seedname_tb.dat`: Cartesian lattice vectors, Hamiltonian blocks, and x/y/z complex position-operator blocks, with R-order/dimension/finite-value checks.
- Add `qalc import --provider wannier90_tb` and optional paired WSVEC import; apply per-`(R,m,n)` translations to both Hamiltonian and position-operator interpolation, and retain lattice/position/WSVEC data.
- Add QALC bundle format v2 with typed, checksummed auxiliary arrays and backward-compatible version-1 loading. The format stores the TB position-operator matrices, R vectors and WSVEC shifts/counts. Enforce 256 MiB combined auxiliary expanded size and 1 MiB manifest limit.
- Add a pinned, checksum-verified real-material `Fe_tb.dat` regression from the official Wannier tutorials snapshot (`1ea0739ca792092de14d492fe035a7f251c5f8d6`, Git blob `c8dd2b86d14e2910e03c2084582b7eb011bcff56`). The test checks 18 Wannier functions, 27 R vectors, the Cartesian lattice, and fixed Gamma-point Hamiltonian and position-operator values; the dataset is downloaded in CI rather than copied into the QALC repository.
- All eight CI jobs passed in [GitHub Actions run 47794883913](https://github.com/AgentZarif/QALC/actions/runs/47794883913); Python 3.10–3.13 ran 361 tests (10 optional live checks skipped in the base matrix), with dedicated live checks for Wannier90 silicon, LaCoO3/WSVEC and real-material Fe combined TB, Kwant, PythTB, and wheel/sdist packaging.

## 2.0.0 development — WSVEC reader byte and header validation

- Add a 256 MiB default byte limit to WSVEC parsing and file reads; the file reader reads at most limit + 1 bytes before rejecting, and the parser independently checks direct text inputs.
- Expose `--max-wsvec-file-bytes` in the CLI and test file-size rejection without bundle creation.
- Validate the upstream `write_ndegen_applied=.true.` semantics: Wannier90 may set this flag with either value of `use_ws_distance`. In both modes QALC must avoid applying weights twice; the false mode is not an invalid header.
- The corrected header semantics passed all eight jobs in [GitHub Actions run 47783343674](https://github.com/AgentZarif/QALC/actions/runs/47783343674).

## 2.0.0 development — bounded WSVEC translation storage

- Add a 1,000,000-total-shift default limit to the Wannier90 WSVEC parser, retaining the existing per-element cap of eight. Check the number of HR matrix elements before building the record-key map and reject an over-budget accumulated shift count before allocating the shift group.
- Expose the total limit through the Python `max_total_shifts` argument and CLI `--max-wsvec-shifts`; add parser- and CLI-level failure tests.
- All eight CI jobs passed in [GitHub Actions run 47777967302](https://github.com/AgentZarif/QALC/actions/runs/47777967302). The Python 3.10–3.13 matrix passed 344 tests (9 optional upstream checks skipped in the dependency-light matrix), and both Wannier90 reference datasets and the packaging job passed.

## 2.0.0 development — WSVEC CLI and Python quickstart coverage

- Add a CLI regression test for `qalc import --provider wannier90 --wsvec`, saving and reloading a bundle with the corrected matrix and WSVEC provenance.
- Extend `examples/wannier90_import_quickstart.py` with an optional `--wsvec` input and add a test that executes the quickstart against a synthetic HR/WSVEC pair.
- All eight CI jobs passed in [GitHub Actions run 47776934883](https://github.com/AgentZarif/QALC/actions/runs/47776934883); Python 3.10–3.13 passed 342 tests (9 optional upstream checks skipped in the dependency-light matrix), and the live two-material Wannier90 plus PythTB/Kwant and packaging jobs passed.
## 2.0.0 development — Wannier90 Wigner-Seitz vector support

- Add optional `seedname_wsvec.dat` parsing and per-`(R,m,n)` Wigner-Seitz phase averaging to Wannier90 HR interpolation.
- Respect `write_ndegen_applied=.true.`: retain provenance and do not apply already-folded shifts twice.
- Add CLI `--wsvec` support, synthetic interpolation/malformed mapping tests, and a pinned live LaCoO3 band-reference test.
- Official LaCoO3 reference (1 band, 371 k-points) passes with maximum absolute energy error 2.42905052357e-05 eV; silicon (8 bands, 190 k-points) remains at 1.45211321421e-05 eV maximum error. The live Wannier90 job passed in [run 47775694492](https://github.com/AgentZarif/QALC/actions/runs/47775694492).
## 2.0.0 development — validate Wannier90 overlap contract

- Add regression assertions that a Wannier90 seedname_hr.dat import is not a generalized eigenproblem and has no separate overlap matrix.
- Add the same assertion to the live pinned silicon test at each of the 190 k-points; retain all eight band-reference, Hermiticity and eigenpair checks.
- All eight CI jobs passed in [GitHub Actions run 47773260966](https://github.com/AgentZarif/QALC/actions/runs/47773260966). Python 3.13 passed 337 tests (8 optional skips); the live provider and packaging jobs passed.
- Correct the release audit: the generic H/S path remains for genuine non-orthogonal bases; the standard Wannier90 .mmn and .r.dat files are not generalized-eigenproblem overlap matrices.

## 2.0.0 development — clarify Wannier90 overlap semantics

- Verify the official Wannier90 file/API documentation before extending provider overlap support. The standard `seedname_hr.dat` is a Hamiltonian in the Wannier-function basis; `seedname.mmn` contains neighboring-k Bloch-state overlaps used during Wannierization, and `seedname.r.dat` contains position-operator matrix elements. Neither is a generalized-eigenproblem overlap matrix, and the official file guide does not document `seedname_sr.dat`.
- Document why the standard Wannier90 import is an ordinary Hermitian eigenproblem, retain generic H/S import for genuinely non-orthogonal external bases, and add unit/live assertions that a Wannier90 HR import has no separate overlap matrix.
- This avoids treating Bloch-neighbor or position matrix elements as `S(k)` and avoids adding an unsupported file-format parser.

## 2.0.0 development — source archive install verification

- Extend the packaging job to install the built sdist with pip in an isolated virtual environment after wheel installation, then repeat the installed CLI and module smoke tests outside the source tree.
- All eight jobs passed in [GitHub Actions run 47772331447](https://github.com/AgentZarif/QALC/actions/runs/47772331447). The source distribution contained 324 entries and the wheel 45; both distribution paths installed and passed CLI/runtime smoke tests.
- Update the preliminary release audit with the sdist installation evidence. This remains a development checkpoint, not a 2.0.0 release approval.

## 2.0.0 development — source and wheel packaging gate

- Extend `MANIFEST.in` to include the QALC 2.0 CLI, interoperability modules, new regression tests and runnable CLI examples in the source distribution while preserving the existing release/data manifest.
- Add a packaging CI job that builds sdist and wheel, checks required source/wheel entries, installs the wheel in a fresh virtual environment, and smoke-tests the installed `qalc` command and runtime imports outside the source tree.
- Packaging and all seven scientific/regression jobs passed in [GitHub Actions run 47771840032](https://github.com/AgentZarif/QALC/actions/runs/47771840032). The build verified 323 source-distribution entries and 45 wheel entries.
- Add the preliminary release assessment at `docs/RELEASE_AUDIT_2.0.0.md`. This is a development audit, not 2.0.0 release approval; the package version remains 1.0.0.

## 2.0.0 development — runnable external-import examples

- Add a parameterized PythTB 2.x factory example, a finalized Kwant finite-system factory example, and a dense H/S NumPy NPZ quickstart that writes JSON provenance metadata.
- Update the CLI guide to use these runnable example files instead of placeholder factory paths.
- Execute the exact PythTB/Kwant example factories through `qalc import` in the dedicated live jobs; execute the NumPy example in a temporary directory and import the generated generalized H/S bundle in the CLI regression suite.
- All seven CI jobs passed in [GitHub Actions run 47771231890](https://github.com/AgentZarif/QALC/actions/runs/47771231890); the unified suite passed 337 tests on Python 3.10–3.13 (8 optional upstream checks skipped in the dependency-light matrix).

## 2.0.0 development — bounded matrix NPZ import

- Preflight matrix `.npz` ZIP entries before NumPy loads arrays: allow only `H.npy` and optional `S.npy`, reject duplicate/unexpected members, and limit expanded archive size to 256 MiB by default (configurable with `--max-uncompressed-bytes`).
- Add regression tests proving oversized and unexpected-member archives are rejected before a `.qalc` bundle is created.
- All seven CI jobs passed in [GitHub Actions run 47770589698](https://github.com/AgentZarif/QALC/actions/runs/47770589698); the Python 3.10–3.13 matrix passed 336 tests, and all live upstream-provider checks passed.

## 2.0.0 development — live CLI provider verification

- Add end-to-end `qalc import` tests using real PythTB 2.0.2 and Kwant 1.5.0 objects returned by temporary Python model factories; each test writes and reloads a `.qalc` bundle and compares the imported matrix with the upstream Hamiltonian.
- Add installed-command smoke checks for `qalc --version`, `qalc --help`, `qalc models --json`, `qalc import --help` and `qalc inspect --help`.
- Expand the unified suite to 334 tests. All seven CI jobs passed in [GitHub Actions run 47770152089](https://github.com/AgentZarif/QALC/actions/runs/47770152089); the Python 3.13 suite ran 334 tests with eight optional upstream methods/classes skipped in the dependency-light environment, while dedicated jobs executed those live checks.

## 2.0.0 development — CLI import and portable-bundle inspection

- Extend the installed `qalc` command with `import` providers for Wannier90, PythTB 2.x, Kwant finite systems and dense NumPy `H`/optional `S` matrices.
- Add trusted Python model-factory loading for PythTB and Kwant; document explicitly that factories execute user-supplied Python code without sandboxing.
- Add `qalc inspect` to verify bundle structure, hashes, matrix dimensions and Hermiticity, then report matrix sparsity and retained provenance.
- Add CLI regression tests for dense H/S import and reload, Wannier90 import, factory-based finite-system import, invalid-bundle rejection, and existing simulation commands.
- Verify the full CLI-integrated suite: 332 tests passed on Python 3.10–3.13; live Kwant 1.5.0, PythTB 2.0.2 and pinned Wannier90 silicon checks also passed in [GitHub Actions run 47769766460](https://github.com/AgentZarif/QALC/actions/runs/47769766460).
- The installed console script remains `qalc`; project package version remains 1.0.0 during QALC 2.0 development.

## 2.0.0 development — PythTB provenance enrichment

- Preserve PythTB 2.x public unit-cell geometry in imported-model metadata: Cartesian lattice vectors, reduced orbital positions, periodic directions, real/reciprocal dimensions, orbital count and spin layout.
- Validate consistency between exposed PythTB geometry properties before accepting the imported Hamiltonian.
- Extend mocked and real PythTB tests to check periodic and finite geometry metadata.
- Enable the QALC interoperability workflow on pushes to `main`; the 2026-12-07 main-branch run passed all seven jobs, including the Python 3.10–3.13 matrix and live Kwant, PythTB and Wannier90 checks. The Python 3.13 regression suite ran 323 tests successfully.

## 2.0.0 development — initial interoperability work

- Added an initial Wannier90 seedname_hr.dat parser with Wigner-Seitz degeneracy handling and reduced-coordinate Bloch Hamiltonian evaluation.
- Added a dependency-light Kwant finite-system matrix adapter that retains per-site orbital multiplicities and checks Hermiticity.
- Added import provenance, strict input checks, malformed-file tests and an allocation guard for large Wannier90 records.
- Added a versioned `.qalc` bundle format with SHA-256 checksums, strict archive-member checks, sparse Hamiltonian/overlap persistence and load-time Hermiticity revalidation.
- Added a generic external-matrix import API for H and optional S, with explicit provider, unit, basis and geometry metadata.
- Added an optional PythTB 2.x `TBModel.hamiltonian` adapter for one periodic Bloch matrix or a finite zero-dimensional matrix, preserving convention-I orbital-position phases and flattened spin bases.
- Added a live PythTB 2.x CI job covering periodic and finite models plus scalar parameter evaluation; all three tests pass against the upstream package.
- Added a standalone PythTB-to-QALC quickstart for periodic and zero-dimensional models.
- Added dedicated live integration CI for Kwant 1.5.0, checking real one- and two-orbital finite systems against analytic matrix/spectrum references.
- Added a pinned official Wannier90 silicon reference test, comparing all eight interpolated bands at 190 k-points against the upstream band output (maximum absolute energy error 1.4521e-05 eV).
- Added explicit quantitative Hermiticity and eigenpair residual reporting for the real Wannier90 reference run.
- Defined the QALC 2.0.0 release direction and acceptance gates in docs/ROADMAP_2.0.md. This is development work, not a 2.0.0 release.

## 1.0.0 — stable release

- Promoted the release candidate to the stable 1.0.0 version and retained a complete release-gate audit and manuscript-style Stage 20 reproducibility note.
- Added independent Stage 20 profile regeneration, transfer-matrix QR reproduction, and seed-bootstrap refit script.
- Added three mathematical regression tests for finite-product similarity, small-pairing limit, and clean transition.
- Added GitHub Actions test matrix, `.gitignore`, contribution guidance, and security notes.
- Removed local build products, machine-specific test logs, egg metadata, and obsolete internal build prompt from the public repository archive.
- Explicitly documented the prior-art status of the Kitaev–Anderson mapping and Born/Thouless formula.

## 0.9.4 — Independent 1D class-D reflection validation

- Adds a two-terminal zero-energy reflection diagnostic for finite Kitaev chains in particle-first Nambu convention.
- Validates Majorana-basis determinant parity against the clean analytic criterion, including explicit undefined handling at the gap closing.
- Adds lead-coupling stability, PHS, scattering-unitarity, seeded-disorder, and matched-profile tests.
- Adds Stage 14 finite-length and disorder audit with prefix-matched transfer-matrix profiles, realization-level CSV/JSON, and full Lyapunov spectra.
- Keeps the 1D invariant separate from the 2D chiral p-wave Chern number; no thermodynamic phase-transition or novelty claim is made.

## 0.9.3 — Two-lead class-D scattering diagnostics

- Added wide-band two-lead scattering matrix for finite BdG samples.
- Added particle-hole and full scattering unitarity checks.
- Added Majorana-basis reflection determinant; parity is undefined unless the reflection block is unitary.
- Added reproducible Stage 13 disorder audit and realization-level CSV/JSON.
- Added regression tests for trivial reflection parity, finite-transmission handling, PHS rejection, and reproducibility.

## 0.9.2 — Quasi-1D transfer-matrix localization

- Adds column-local block construction for open-transverse spinless chiral p-wave BdG strips.
- Adds QR-stabilized transfer-matrix Lyapunov-spectrum and zero-energy localization-length estimates.
- Adds explicit finite disorder profiles and matched-seed width/disorder sweeps.
- Adds a width-one Kitaev-chain analytic transfer-exponent benchmark and finite-Hamiltonian block-reconstruction tests.
- Adds Stage 12 reproducible CSV/JSON/figure outputs and a scientific-scope report.
- Explicitly limits interpretation to finite-width quasi-1D diagnostics; no 2D thermodynamic mobility gap or critical point is claimed.

## 0.9.1 — Statistical reliability audit for class-D disorder studies

- Adds Wilson score intervals for defined-Bott and nontrivial-Bott realization fractions.
- Adds reproducible realization-level bootstrap intervals for median positive quasiparticle gaps.
- Corrects the Stage 10 topological-fraction classification: both Bott +1 and Bott -1 are nontrivial; signs and undefined outcomes are now reported separately.
- Adds matched-seed cluster-bootstrap estimates of adjacent-size curve crossings, including the crossing-detection rate and conditional percentile interval.
- Adds Stage 11 audit driver, summary CSV/JSON outputs, and uncertainty/crossing figures.
- Explicitly distinguishes finite-ensemble confidence intervals from thermodynamic critical-point inference.



## 0.9.6 — disordered Kitaev-chain finite-size scaling

- Added Stage 16 nested-prefix disorder ensembles for the signed Majorana Lyapunov exponent.
- Added seed-bootstrap 95% intervals and paired-seed bootstrap estimates of positive-chemical-potential zero crossings at each length.
- Added selected matched reflection/Pfaffian/transfer spot checks around the estimated crossover.
- Retained finite-size, disorder-model, grid-resolution, and bootstrap-scope caveats; no thermodynamic phase boundary is claimed.

## 0.9.5 — independent 1D class-D invariant cross-validation

- Added a real-space periodic/antiperiodic Majorana Pfaffian parity-switch diagnostic for the real spinless Kitaev chain.
- Added a QR-stabilized signed zero-energy Majorana recurrence transfer diagnostic. Its largest Lyapunov exponent distinguishes topological and trivial candidates in the clean gapped chain; near-zero values remain undefined.
- Added Stage 15, comparing these independently constructed diagnostics with the open-chain reflection parity on exactly matched disorder-profile prefixes and multiple lengths.
- Kept scope explicit: real nearest-neighbour pairing, 1D spinless class D, finite-size validation only.


## 0.9.7 — focused zero-chemical-potential disorder scaling

- Adds Stage 17, a high-seed-count finite-size study of the zero-energy Majorana Lyapunov exponent at mu=0.
- Evaluates 64 independent disorder profiles on nested length prefixes, with common standardized profiles rescaled across W.
- Adds a batched explicit 2x2 QR recurrence checked against the scalar QALC recurrence.
- Adds paired-seed bootstrap confidence intervals for the W crossing and explicit no-crossing / out-of-scan outcomes.
- Reports finite-size drift and non-monotone bootstrap curves; no thermodynamic critical disorder is claimed.

## 0.9.8 — matched-variance disorder-distribution robustness

- Adds Stage 18 comparing iid box, iid Gaussian, and stationary Gaussian AR(1) onsite disorder at matched theoretical variance.
- Reports disorder strength in standard-deviation units and explicitly converts the Stage 17 box half-width convention via W_box = sqrt(3) sigma.
- Adds nested-prefix, multi-seed batched QR exponents; seed-bootstrap finite-size crossing intervals; paired model-difference bootstrap; and split-half seed-bank checks.
- Adds finite-ring Pfaffian and open-chain reflection spot checks on identical disorder-profile prefixes, preserving undefined classifications.
- Reports empirical profile variance and lag-one correlations so the intended ensemble matching is auditable; no universality or thermodynamic-limit claim is made.


## 0.9.9
- Added pole-safe homogeneous/projective Riccati propagation for the zero-energy Majorana recurrence, with log-amplitude accumulation and explicit finite-size classification tolerance.
- Added binary iid and negative-correlation Gaussian AR(1) disorder generators at matched theoretical variance.
- Added Stage 19 QR-versus-Riccati cross-checks, paired seed-bootstrap crossing estimates, disorder profile audits, and figures.
- Explicitly documents that QR and Riccati are distinct numerical implementations of the same recurrence, not independent physical invariants.


## 0.10.0 — exact Anderson reduction and weak-disorder theory validation

- Added the exact similarity transformation from the real zero-energy Kitaev Majorana recurrence to the one-dimensional Anderson equation, including the clean Lyapunov offset.
- Added the generic-energy Born/Thouless coefficient with the disorder power spectrum evaluated at `2k`, including the unit-variance AR(1) spectral density and explicit band-centre, band-edge, and selected commensurability guards.
- Added Stage 20 direct-Anderson projective propagation, compared against the transformed Kitaev QR calculation on matched profiles and nonzero chemical potentials.
- Fit finite-window numerical exponents to `c2*sigma^2 + c4*sigma^4`, with paired seed bootstrap intervals.
- Added optional Numba acceleration with a tested NumPy fallback.
- Documented the exact derivation, assumptions, literature context, and limits. The stage validates a known asymptotic formula; it does not claim a new localization law or thermodynamic phase boundary.
