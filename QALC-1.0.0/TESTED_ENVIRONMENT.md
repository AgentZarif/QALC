# Tested environment

## QALC 2.0 CLI interoperability validation — 2026-12-07

The installed `qalc` entry point now exposes `import` and `inspect`. CLI import paths cover one selected Wannier90 Bloch matrix, one PythTB 2.x matrix from a user-supplied model factory, a finalized Kwant finite-system matrix from a user-supplied factory, and a dense NumPy `.npz` file containing `H` and optional `S`. Imports are checked and saved as the versioned `.qalc` bundle. Inspection reloads the bundle, validates archive structure and checksums, reconstructs the matrices and reruns the Hermiticity audit.

The CLI test module is part of the unified suite. The full suite passed **332 tests** on Python 3.10, 3.11, 3.12 and 3.13 (six optional upstream methods/classes are skipped in the dependency-light matrix). The dedicated real-upstream jobs also passed for Kwant 1.5.0, PythTB 2.0.2 and the pinned Wannier90 silicon reference. All seven jobs passed in [GitHub Actions run 47769766460](https://github.com/AgentZarif/QALC/actions/runs/47769766460). The Python 3.13 run reports 332 tests, OK (skipped=6).

QALC 0.9.5 release validation was performed in:

- Python 3.13.5
- NumPy 2.3.5
- SciPy 1.17.0
- SymPy 1.14.0
- setuptools 82.0.1

The full unittest suite passed 244/244 tests. Stage 15 ran 72 matched finite-chain samples; all 58 samples where reflection, Pfaffian, and transfer indices were all defined agreed, and all 18 clean analytic comparisons matched. See `QALC_0.9.5_RELEASE_REPORT.md` for the residuals and scope limitations.

This is a tested configuration, not a claim that every supported Python version or dependency combination has been exercised.


## QALC 0.10.0 validation

Stage 20 was run with Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, Matplotlib from the project environment, and optional Numba acceleration. The complete unified `unittest` suite passed 281/281 tests. The NumPy fallback is separately compared with the Numba kernel by a regression test. Package extraction and installation checks are recorded in `QALC_0.10.0_RELEASE_REPORT.md`.


## QALC 1.0.0 release validation

Local validation was performed on Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0, Matplotlib 3.10.8, Numba 0.65.1, and setuptools 82.0.1. The complete stdlib `unittest` runner passed **284/284 tests**; pytest independently reported **284 passed and 53 subtests passed**. The Stage 20 full driver regenerated its raw ensemble, fit table, mapping audit, and Lyapunov summary exactly at serialized precision. The independent audit script reproduced 4,032 selected observations with maximum absolute difference `4.856e-14` and independently recovered the 20/21 Born-coefficient interval-containment result.

The 1.0.0 wheel was built without dependency resolution, installed into an isolated target directory, and its package imports and Stage 20 functions were smoke-tested. GitHub Actions is configured for Python 3.10–3.13; hosted CI has not yet run, so cross-version validation remains pending.


The GitHub Actions workflow defines a Python 3.10–3.13 matrix. Those hosted jobs have not yet run; only the local Python 3.13.5 environment is claimed as tested.

## QALC 2.0 interoperability development validation — 2026-12-07

The QALC 2.0 branch adds 33 core integration and portable-bundle tests to the 284-test 1.0.0 baseline. The unified runner registers 322 tests, including two live-Kwant, three live-PythTB and one live-Wannier90 test. In the dependency-light Python 3.10–3.13 matrix, the six live upstream test methods/classes are skipped because the optional packages or reference files are absent. Dedicated jobs install/fetch those inputs and execute all six. The full Python matrix passed on Python 3.10–3.13 in [GitHub Actions run 47759223513](https://github.com/AgentZarif/QALC/actions/runs/47759223513).

Core tests cover synthetic Wannier90 fixtures, degeneracy handling, malformed/incomplete files, non-finite inputs, parser allocation limits, generic external H/S import, non-orthogonal generalized eigenproblems, mocked Kwant and PythTB APIs, and portable bundle round-trips, checksums, and archive rejection cases.

## QALC 2.0 external-model integration validation

The dedicated jobs exercise real upstream programs:

- **Kwant 1.5.0:** a real finalized two-site single-orbital chain and a two-site two-orbital chain are imported. The single-orbital Hamiltonian matrix and eigenvalues are compared with an independently constructed analytic NumPy reference.
- **PythTB 2.x:** real periodic and finite two-orbital models are imported; QALC matrices are compared directly to the public `TBModel.hamiltonian` results. A third test checks scalar model-parameter evaluation. The periodic fixture uses distinct orbital positions and inter-cell hopping, exercising the upstream convention-I phase factors.
- **Wannier90 silicon tutorial:** files from pinned commit `1ea0739ca792092de14d492fe035a7f251c5f8d6` are fetched and Git-blob-verified. QALC parses the 8-Wannier / 93-R-vector Hamiltonian and compares all eight interpolated bands at all 190 supplied k-points against the upstream `silicon_band.dat` output. The maximum absolute band-energy error is `1.45211321421e-05 eV`; maximum Hermiticity residual is `2.65e-16`; maximum eigenpair residual is `4.23e-14`.

The tutorial data are fetched at the pinned revision during CI and are not redistributed in QALC. All three upstream integration jobs passed in run [47759223513](https://github.com/AgentZarif/QALC/actions/runs/47759223513).

## QALC 2.0 PythTB metadata validation — 2026-12-07

The PythTB adapter now copies the public source-model descriptors exposed by PythTB 2.x into the JSON metadata: Cartesian lattice vectors, reduced-coordinate orbital positions, periodic directions, real- and reciprocal-space dimensions, orbitals per unit cell, and spin layout. These are source unit-cell descriptors; the adapter still does not serialize hopping terms, finite supercell/cut construction, or the upstream model object.

The expanded unified suite passed **323 tests** on Python 3.10, 3.11, 3.12 and 3.13. In the dependency-light matrix, the six live upstream methods/classes are skipped when their optional packages/reference data are unavailable; dedicated jobs then exercise those sources directly. The PythTB 2.0.2 live tests all passed, as did Kwant 1.5.0 and the pinned Wannier90 silicon reference test. All seven jobs passed in [GitHub Actions run 47768165637](https://github.com/AgentZarif/QALC/actions/runs/47768165637). The Python 3.13 log records 323 tests completed successfully.
## QALC 2.0 live CLI provider validation — 2026-12-07

The CLI now has end-to-end live tests that execute `qalc import` with real PythTB 2.0.2 and Kwant 1.5.0 objects returned by temporary Python model factories, save the resulting `.qalc` bundles, reload them, and compare the imported matrices with the upstream model matrices. The Python 3.10–3.13 matrix also smoke-tests the installed `qalc` console script with `qalc --version`, `qalc --help`, `qalc models --json`, `qalc import --help` and `qalc inspect --help`.

The unified regression suite passed **336 tests** on Python 3.10, 3.11, 3.12 and 3.13. Eight optional upstream methods/classes are skipped in the dependency-light matrix and run in dedicated jobs. Live CLI test evidence: Kwant job ran 3 tests successfully; PythTB job ran 4 tests successfully; the pinned Wannier90 test also passed. Python 3.13 reports 336 tests, OK (skipped=8).


## QALC 2.0 matrix NPZ input hardening — 2026-12-07

Before NumPy reads a generic matrix input, the CLI inspects the ZIP central directory. It accepts only `H.npy` and optional `S.npy`, rejects duplicate or unexpected members, and checks total expanded size against a configurable limit (256 MiB by default). Tests verify that oversized and unexpected-member archives exit with an error and do not create a bundle.

All seven jobs passed in [GitHub Actions run 47770589698](https://github.com/AgentZarif/QALC/actions/runs/47770589698). The 336-test Python 3.10–3.13 regression matrix passed, as did the live Kwant 1.5.0, PythTB 2.0.2 and pinned Wannier90 reference jobs.


## QALC 2.0 runnable import examples — 2026-12-07

Three runnable examples now accompany the CLI guide: a parameterized PythTB 2.x model factory, a finalized Kwant finite-system factory, and a dense NumPy `H`/optional `S` writer that also emits JSON metadata. The PythTB and Kwant live CLI tests execute the exact example files, save bundles, reload them, and compare the imported matrix with the upstream model result. The NumPy example is executed in a temporary directory and its files are imported through the CLI as a generalized eigenproblem.

All seven jobs passed in [GitHub Actions run 47771231890](https://github.com/AgentZarif/QALC/actions/runs/47771231890). The unified matrix passed **337 tests** on Python 3.10–3.13; Python 3.13 reports 337 tests, OK (skipped=8). The live PythTB job passed 4 tests, including the CLI example; the live Kwant job passed 3 tests, including the CLI example; the pinned Wannier90 reference job passed.


## QALC 2.0 distribution build and isolated wheel validation — 2026-12-07

A new packaging CI job builds one source distribution and one wheel. The source archive is checked for the QALC 2.0 CLI, integration and bundle modules, regression tests, docs and runnable import examples; the wheel is checked for the required runtime modules. The CI job then installs the built wheel in a fresh virtual environment and runs `qalc --version`, `qalc --help`, `qalc models --json`, `qalc import --help`, `qalc inspect --help`, and import smoke tests from outside the source tree.

The packaging job succeeded in [GitHub Actions run 47771840032](https://github.com/AgentZarif/QALC/actions/runs/47771840032). It verified 323 source-distribution entries and 45 wheel entries; the built wheel installed successfully and its CLI/runtime imports passed. The same run's Python 3.10–3.13 matrix passed 337 tests, and the dedicated live Kwant, PythTB and Wannier90 jobs all passed.

This is an Ubuntu packaging check. Windows/macOS distribution behavior is not yet established, and QALC remains package version 1.0.0. The preliminary release assessment is in [docs/RELEASE_AUDIT_2.0.0.md](docs/RELEASE_AUDIT_2.0.0.md); it is not final release approval.


## QALC 2.0 source-distribution installation check — 2026-12-07

The packaging job now validates both distribution paths. It builds an sdist and wheel, checks the required entries, installs the wheel in a clean virtual environment, and smoke-tests the installed `qalc` command and runtime imports. It then installs the sdist into that environment with pip, causing pip to build/install from the source archive, and repeats the CLI/module smoke tests outside the source tree.

All eight jobs passed in [GitHub Actions run 47772331447](https://github.com/AgentZarif/QALC/actions/runs/47772331447). The source archive contained 324 entries; the wheel contained 45. The package job passed wheel installation and source-archive installation; the Python 3.10–3.13 regression jobs and all live upstream checks also passed. Package version is still 1.0.0. The preliminary 2.0 assessment is [docs/RELEASE_AUDIT_2.0.0.md](docs/RELEASE_AUDIT_2.0.0.md).


## QALC 2.0 Wannier90 overlap semantics — 2026-12-07

The Wannier90 adapter's matrix contract is now explicitly tested as an ordinary eigenproblem: importing `seedname_hr.dat` produces no generalized overlap matrix. This matches the official Wannier90 description: the Hamiltonian is written in the Wannier-function basis; `seedname.mmn` contains neighboring-k overlaps between cell-periodic Bloch states for the Wannierization procedure, and `seedname.r.dat` contains position-operator matrix elements. Neither file is the `S(k)` matrix for `Hc=ESc). The official file guide does not document a `seedname_sr.dat` output. See [Wannier90 methodology](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/methodology/), [file formats](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/files/) and [post-processing](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/postproc/).


## QALC 2.0 Wannier90 overlap clarification verification — 2026-12-07

The regression suite now asserts that importing `seedname_hr.dat` produces an ordinary Wannier-basis Hamiltonian with no separate generalized overlap matrix. The live pinned Wannier90 silicon reference loop makes the same assertion at all 190 k-points while retaining the band, Hermiticity and eigenpair comparisons.

All eight jobs passed in [GitHub Actions run 47773260966](https://github.com/AgentZarif/QALC/actions/runs/47773260966). Python 3.13 ran 337 tests, OK (skipped=8); the dedicated live Wannier90, Kwant and PythTB jobs passed; and the packaging job passed both wheel and sdist install checks. The Wannier90 reference residuals remain: maximum band error 1.45211321421e-05 eV, maximum Hermiticity residual 2.65e-16 and maximum eigenpair residual 4.23e-14.


## QALC 2.0 Wannier90 Wigner-Seitz vector validation — 2026-12-07

The Wannier90 reader accepts an optional paired `seedname_wsvec.dat`. For `use_ws_distance=.true.`, the importer uses the per-matrix-element Wigner-Seitz translations and divides each Fourier contribution by the HR degeneracy and shift multiplicity. If the header says `write_ndegen_applied=.true.`, QALC records this and does not apply the translations a second time.

The dedicated live job validates two official upstream examples from pinned commit `1ea0739ca792092de14d492fe035a7f251c5f8d6`: silicon (8 bands, 190 k-points; max energy error 1.45211321421e-05 eV) and LaCoO3 with WSVEC (1 band, 371 k-points; max energy error 2.42905052357e-05 eV; max Hermiticity residual 8.9e-17; max eigenpair residual 2.23e-17). The WSVEC test ran successfully in [run 47775694492](https://github.com/AgentZarif/QALC/actions/runs/47775694492).

## QALC 2.0 WSVEC CLI and runnable quickstart validation — 2026-12-07

The Wannier90 `qalc import` command now accepts `--wsvec` to import the HR matrix with its paired Wigner-Seitz translation file. The CLI test saves and reloads a `.qalc` bundle and verifies the WSVEC metadata and corrected Bloch matrix. The Python `examples/wannier90_import_quickstart.py` also accepts `--wsvec`; a regression test executes it against a synthetic HR/WSVEC pair.

All eight jobs passed in [GitHub Actions run 47776934883](https://github.com/AgentZarif/QALC/actions/runs/47776934883). The unified matrix passed **342 tests** on Python 3.10–3.13; Python 3.13 reports 342 tests, OK (skipped=9). Live Wannier90 passed both pinned references: silicon (8 bands, 190 k-points; max energy error 1.45211321421e-05 eV) and LaCoO3 with WSVEC (1 band, 371 k-points; max energy error 2.42905052357e-05 eV). The package job installed both wheel and sdist and passed the installed CLI/module smoke tests.

## QALC 2.0 WSVEC total-shift allocation guard — 2026-12-07

The WSVEC parser now enforces a total-shift allocation limit of 1,000,000 by default, in addition to the per-element maximum of eight shifts. The parser rejects an HR model whose number of matrix elements already exceeds the configured budget before constructing the key map. It also counts incoming shifts and rejects an over-budget file before allocating the corresponding shift group. Python APIs accept `max_total_shifts`; the CLI accepts `--max-wsvec-shifts`.

The regression suite covers both the parser-level limit and CLI rejection without bundle creation. All eight jobs passed in [GitHub Actions run 47777967302](https://github.com/AgentZarif/QALC/actions/runs/47777967302). The unified suite passed **344 tests** on Python 3.10–3.13; Python 3.13 reports 344 tests, OK (skipped=9). Live silicon and LaCoO3 WSVEC references, PythTB and Kwant integrations, and both wheel/sdist installation checks passed.


## QALC 2.0 Wannier90 combined TB and bundle-v2 validation — 2026-12-07

The Wannier90 combined `seedname_tb.dat` parser now reads the three Cartesian lattice vectors (Angstrom), the real-space Hamiltonian blocks, and all three complex position-operator components. It validates the dimensions, finite values, lattice independence, matrix index coverage and exact R-vector order between H and position data. The Python API evaluates both the Bloch Hamiltonian and the three position-operator matrices. Optional WSVEC translations are applied per `(R,m,n)` to both interpolation paths; when weights are already applied the WSVEC file is treated as informational.

The resulting `.qalc` bundle uses file-format version 2 and saves position matrices, their R vectors, and WSVEC shift vectors/counts as typed, checksummed auxiliary arrays. The loader remains backward-compatible with format version 1. Auxiliary dtypes/shapes and total expanded size are checked before loading; manifests above 1 MiB are rejected before save.

The CLI exposes `qalc import --provider wannier90_tb`; the documented Python quickstart is executed against a writer-compatible TB/WSVEC fixture and its bundle is reloaded. The dedicated live Wannier90 job now also fetches the real `Fe_tb.dat` file from the pinned upstream tutorial snapshot `1ea0739ca792092de14d492fe035a7f251c5f8d6`, verifies Git blob `c8dd2b86d14e2910e03c2084582b7eb011bcff56`, and checks the imported 18-orbital, 27-R model, lattice vectors, Gamma-point Hamiltonian diagonals (34.3117707596 and 15.345036564 eV), and x-position matrix element (-0.58700089436 Angstrom). This real-file test is complemented by an independent-reader spectral cross-check, documented below; it does not claim independent DFT or experimental accuracy.

All eight jobs passed in [GitHub Actions run 47794883913](https://github.com/AgentZarif/QALC/actions/runs/47794883913). The Python 3.10–3.13 suite ran **361 tests** (10 optional live checks skipped in the dependency-light matrix). Dedicated live jobs passed Kwant 1.5.0, PythTB 2.0.2, silicon (8 bands/190 k-points), LaCoO3/WSVEC (1 band/371 k-points), and the real Fe combined-TB parser check. The package job verified 325 sdist entries and 45 wheel entries, then installed and smoke-tested both distributions.



## QALC 2.0 Fe combined-TB spectral cross-check — 2026-12-07

The dedicated live job installs WannierBerri 26.11 and reads the same checksum-pinned `Fe_tb.dat` file that QALC reads, paired with its matching `Fe.win` `kpoint_path`. It samples five points per path segment (37 unique points total) and compares the 18 raw band eigenvalues. To avoid averaging near-degenerate states, the WannierBerri `Energy` tabulator is configured with `degen_thresh=0`; the default 1e-4 eV grouping average is measured separately and reaches 3.49354009543e-05 eV.

Results: maximum QALC–WannierBerri raw eigenvalue error **6.03961325396e-14 eV**; maximum raw Hermiticity residual **7.1607233461e-15 eV**; weighted real-space hopping and directly assembled Bloch matrices match at printed precision (maximum difference **0 eV**); WannierBerri `Data_K` matrix/eigenspectrum checks are within 8.52651282912e-14 eV. This establishes a strong reader/interpolation consistency check on the same TB model, not an independent DFT or experimental benchmark.

All **nine** jobs passed in [GitHub Actions run 47805291138](https://github.com/AgentZarif/QALC/actions/runs/47805291138). The Python 3.10–3.13 regression matrix reports 362 tests with 10 optional checks skipped in the dependency-light environment; dedicated live jobs ran the upstream checks, and the package job verified 326 source-distribution entries and 45 wheel entries, installed both distributions in isolated environments, and smoke-tested the CLI.


## QALC 2.0 Fe Bloch position-operator cross-check — 2026-12-07

The pinned Fe `Fe_tb.dat` file was read independently by QALC and WannierBerri 26.11 in the source file's native convention II (`convention_II_to_I=False`). The comparison covers all three Cartesian position-operator components, all 27 real-space R blocks, and 37 k-points from the matching `Fe.win` path.

Results: maximum real-space position-matrix difference **0 Angstrom** at printed precision; maximum difference between the direct Bloch Fourier sums **5.55111773712e-16 Angstrom**; maximum difference between Hermitian-projected Bloch matrices **5.55111512313e-16 Angstrom**. The raw convention-II Bloch sum has an anti-Hermitian residual as large as **0.138875428406 Angstrom**. WannierBerri projects the AA matrix onto its Hermitian part before use; QALC now follows that convention by default, while `position_operator_bloch(k, hermitian=False)` returns the raw sum for diagnostics. The stored real-space data are not altered by the projection. QALC also exposes `wannier_centers_cart_angstrom()` and `convention_ii_to_i=True`, applying the same R=0 centre subtraction as WannierBerri's default reader. The inferred centre vectors match at printed precision and the convention-I Bloch matrices agree within **2.72351585728e-16 Angstrom**.

All nine jobs passed in [GitHub Actions run 47805291138](https://github.com/AgentZarif/QALC/actions/runs/47805291138). The Python 3.10–3.13 suite ran **362 tests** (10 optional checks skipped in the dependency-light matrix); live WannierBerri, Wannier90, Kwant and PythTB checks and wheel/sdist packaging all passed. The source distribution contains 326 entries and the wheel 45.

## QALC 2.0 Te Hamiltonian and Bloch position-operator cross-check — 2026-12-07

The dedicated WannierBerri 26.11 job now checks a second pinned combined-TB model: tellurium (Te_tb.dat, Git blob 31fda41b4e629cbf877aa9a72dadba8d5874321c) with its matching Te.win input (Git blob 7fb58c66981640462e878974818c97be96a99247) from the same Wannier-tutorial snapshot. This model contains 24 Wannier functions and 195 R vectors; the position comparison samples 37 points from the matching path. Both inputs are fetched in CI and verified by their Git blob hashes.

Results: maximum real-space position-matrix difference **0 Angstrom**; maximum raw Bloch-matrix difference **5.3290732206e-15 Angstrom**; maximum Hermitian-projected Bloch-matrix difference **5.3290705182e-15 Angstrom**; maximum Wannier-centre difference **0 Angstrom**; and maximum convention-I Bloch-matrix difference **2.77555756156e-15 Angstrom**. The raw convention-II sum has an anti-Hermitian residual up to **0.805682698403 Angstrom**, while the default projected matrices have zero residual at the reported precision. This is a cross-reader comparison of the same input model, not a DFT or experimental accuracy benchmark. The same spinor-enabled Te file's Hamiltonian comparison also passes: weighted real-space hopping matrices differ by **0 eV**, Bloch Hamiltonian matrices by at most **9.76998110138e-15 eV**, and the 24 band energies by at most **1.86517468137e-14 eV** across the same 37 path points; WannierBerri's reference Hamiltonian Hermiticity residual is zero at the reported precision.

All **nine** jobs passed in [GitHub Actions run 47850488818](https://github.com/AgentZarif/QALC/actions/runs/47850488818). Python 3.13 ran 362 tests (10 skipped); the dedicated WannierBerri job passed Fe and Te spectra plus Fe and Te position matrices; the package job verified 326 source-distribution entries and 45 wheel entries and installed/smoke-tested both distributions.

The same dedicated live job also validates a real Te `.qalc` bundle round trip. QALC saves the 24-dimensional Te Hamiltonian, source-convention metadata, Cartesian lattice vectors, 195 R vectors and full position-operator array, then reloads and compares them with the source model. The stored position array has shape `(195, 3, 24, 24)` (5,391,360 uncompressed bytes); the complete bundle is 5,101,877 bytes. Hamiltonian and auxiliary position data pass exact or tight-tolerance round-trip assertions. Five live WannierBerri-job tests now pass (Fe spectrum and position, Te spectrum, position and bundle round trip). All nine jobs passed on code commit [166b4e8](https://github.com/AgentZarif/QALC/commit/166b4e8a739a377906eaebe55b5ea68665602ccd) in [run 47851591422](https://github.com/AgentZarif/QALC/actions/runs/47851591422).
## QALC 2.0 combined-TB WSVEC position interpolation — 2026-12-07

A second pinned external fixture pair now exercises Wigner-Seitz translations on a combined Wannier90 TB file, including all three Cartesian position-operator components. The files are from the test data of mathunje/sbewh at commit 0f40ca05262372d1fee0851c3c9e9e9518d64f2e: example_tb.dat (Git blob 195bc6a65f77b7ae9d0024e069144558d5675b50) and example_wsvec.dat (Git blob 560bd9d0d9333ff6af4a6fce3eb03d743e2cee70). CI downloads both at that immutable commit and verifies their Git blob hashes. The fixture contains 2 Wannier functions, 21 folded R vectors and 84 pair-specific translation groups, with multiplicities from 1 to 4; its material identity is not established by the source fixture.

The live test separately expands each (R,m,n) element over R+T, applies 1/(ndegen(R) × number_of_shifts), and performs a plain Fourier sum. This follows the independent real-space expansion implemented by the fixture repository's w90_calcRealSpaceOperators(tb, wsvec) in code/src/util/w90util.cpp; that repository also has tests for the real TB and WSVEC records in code/tests/w90util.cpp. The QALC test does not import or execute that C++ library. Two raw source matrix values are checked against values asserted by that reference test.

Across 7 generic k-points, QALC's folded-grid interpolation agrees with the independently expanded R-sum within 8.88224096745e-16 eV for the Hamiltonian, 9.11891567444e-16 Angstrom for raw position matrices, and 8.881784197e-16 Angstrom for Hermitian-projected position matrices. The raw position Bloch matrices have an anti-Hermitian residual up to 0.108946281 Angstrom. The WSVEC-bearing .qalc bundle round trip also preserves the real-space position arrays, R vectors, shift vectors and shift counts.

A second regression derives an expanded combined-TB file from the same pinned pair, sets write_ndegen_applied=true in the informational WSVEC header, and verifies that QALC does not apply the shifts again. Across 4 k-points, the plain expanded Fourier sums agree within 8.8906901101e-16 eV for H and 8.881784197e-16 Angstrom for raw position matrices. This expanded file is generated by the test from the pinned pair; it is not a separately downloaded Wannier90 output.

All nine jobs passed in [GitHub Actions run 47858334039](https://github.com/AgentZarif/QALC/actions/runs/47858334039). The Python 3.10–3.13 matrix ran 362 tests (10 skipped); the dedicated live Wannier90 step passed the three TB+WSVEC tests as well as the silicon, LaCoO3 and Fe checks; and packaging verified 326 source-distribution entries and 45 wheel entries.


## QALC 2.0 PythTB numeric source-model reconstruction — 2026-12-08

The PythTB 2.x adapter now preserves numeric source-model terms when the public `onsite` and `hoppings` properties and source lattice descriptors are available. The snapshot records onsite energies, complex/spinful hopping amplitudes, orbital pairs, full-real-space-dimension lattice displacement vectors, lattice vectors, reduced orbital coordinates, periodic directions, and the public `assume_position_operator_diagonal` flag. Parameterized models are materialized through `with_parameters(**params)`; user callables and code are not serialized. The optional `reconstruct_pythtb_model` API rebuilds the numeric Hamiltonian and verifies the imported matrix before returning the model. Missing source properties or unresolved parameters yield an explicit matrix-only fallback.

The dedicated PythTB 2.x job ran **7 live tests**, covering periodic, finite, mixed open/periodic, spinful, scalar-parameter, CLI bundle round-trip and position-assumption reconstruction. The Python 3.10–3.13 regression matrix passed; Python 3.13 reported **366 tests, OK (skipped=14)**. All nine jobs passed in [GitHub Actions run 48068403648](https://github.com/AgentZarif/QALC/actions/runs/48068403648), including live Kwant, Wannier90, WannierBerri and source/wheel packaging.

This snapshot preserves a numeric Hamiltonian representation, not all PythTB functionality. It does not retain Python source/callables or separately attached position-operator/observable matrices. The package version is still 1.0.0; this development work does not constitute a 2.0.0 release approval.


## QALC 2.0 finite Kwant graph reconstruction — 2026-12-08

The Kwant adapter now stores public Cartesian positions for finalized finite-system sites, when available, in a checksummed `.qalc` auxiliary array. `reconstruct_kwant_system(imported)` reconstructs the finite-region single-particle Hamiltonian as a generic Kwant graph using the matrix's onsite and intersite blocks, the saved site positions and the per-site orbital counts. Reconstruction verifies the matrix against the imported Hamiltonian and supports nonuniform site orbital counts. Family names, tag representations and lead count are retained as provenance; original site-family identity, lattice primitive vectors, translational symmetries, attached leads and user model code are not reconstructed. Systems lacking public site geometry use an explicit matrix-only fallback.

The dedicated live Kwant 1.5.0 job passed **4 tests**, including a nonuniform 1/2-orbital finite system and CLI bundle reconstruction. The live PythTB 2.x job passed **7 tests** covering periodic, finite, mixed open/periodic, spinful, parameterized, CLI bundle and position-assumption cases. The Python 3.10–3.13 regression matrix passed; each version reported **368 tests, OK (skipped=15)**. All nine jobs passed in [GitHub Actions run 48071498788](https://github.com/AgentZarif/QALC/actions/runs/48071498788), including pinned Wannier90 references, WannierBerri comparisons and source/wheel packaging.

The package version is still 1.0.0 and the `.qalc` schema remains version 2; these development changes do not constitute 2.0.0 release approval.


## QALC 2.0 Wannier90 real-space source-model snapshots — 2026-12-08

Wannier90 HR imports now preserve numeric real-space hopping matrices, R vectors and degeneracy weights in the `.qalc` bundle. Active WSVEC imports also preserve per-matrix-element shift vectors/counts; the `write_ndegen_applied` case is recorded without reapplying the shifts. `reconstruct_wannier90_hr(imported)` reconstructs a numeric HR model and verifies the original imported Bloch matrix, then supports evaluation at new reduced-coordinate k-points. Combined TB imports additionally preserve the lattice and three Cartesian position-operator components; `reconstruct_wannier90_tb(imported)` restores the numeric Hamiltonian-plus-position model and verifies consistent R/WSVEC data.

The regression suite covers HR reconstruction at new k-points, active and pre-applied WSVEC, combined TB reconstruction and position interpolation, and a CLI `.qalc` reload/reconstruction path. Python 3.10–3.13 all passed **371 tests, 15 optional skips**. In [GitHub Actions run 48074206706](https://github.com/AgentZarif/QALC/actions/runs/48074206706), live Kwant, PythTB, WannierBerri, packaging and all four Python regression jobs have passed; the pinned live Wannier90 reference job is still in progress.

The snapshot preserves the numeric source model, not the full Wannierization workflow, original input deck, upstream executable settings or unrelated calculation artifacts. Package version remains 1.0.0 and `.qalc` schema version remains 2.


## QALC 2.0 CLI evaluation of saved external models — 2026-12-09

The installed CLI now provides `qalc evaluate bundle.qalc`. Without a new k-point it solves the matrix stored in the bundle, including generalized H/S problems. With `--k-point`, it reconstructs a numeric Wannier90 HR/combined-TB or PythTB model and evaluates the requested reduced-coordinate point. It does not silently reuse the import-point matrix for a new point. Combined-TB output also includes shape and Frobenius norms for the x/y/z position-operator matrices. Reports retain source unit and basis declarations, matrix Hermiticity residual, eigensolver method, selected eigenvalues, eigenpair residuals and orthogonality residual. A finite-only provider rejects `--k-point` rather than pretending to be periodic.

All nine jobs passed in [GitHub Actions run 48329861781](https://github.com/AgentZarif/QALC/actions/runs/48329861781). Python 3.10–3.13 each ran **374 tests, OK (skipped=15)**. Live Kwant, PythTB, Wannier90, WannierBerri and source/wheel packaging jobs passed. The PythTB live job includes an end-to-end CLI evaluation at a new k-point; the Wannier90 job retains its pinned silicon and TB+WSVEC checks.

The command evaluates a selected set of eigenpairs (default up to six) and does not calculate a band path or infer topology. Package version remains 1.0.0 and `.qalc` schema remains version 2.


## QALC 2.0 cross-platform wheel/sdist portability — 2026-12-09

A dedicated GitHub Actions matrix now builds and installs QALC on `ubuntu-latest`, `windows-latest` and `macos-latest`. Each runner builds both wheel and source distributions, installs the wheel, smoke-tests the installed CLI and module imports outside the repository, creates a small dense H `.npz`, imports it into `.qalc`, and runs `qalc evaluate` to verify the saved-bundle workflow. The same smoke test is repeated after installing the source distribution. All three platform jobs passed in [GitHub Actions run 48331891491](https://github.com/AgentZarif/QALC/actions/runs/48331891491).

The same run passed all twelve jobs: the Python 3.10–3.13 matrix (374 tests per version, 15 optional skips), live Kwant/PythTB/Wannier90/WannierBerri, the existing Linux source/wheel package-build check, and the three platform-portability jobs.

This establishes build/install/CLI portability for the hosted runner images and Python 3.12. It is not a guarantee for every operating-system release, architecture, or arbitrary user environment. Package version remains 1.0.0 and `.qalc` schema remains version 2.


## QALC 2.0 SciPy sparse NPZ matrix import — 2026-12-09

The generic matrix CLI now supports SciPy CSR/CSC `.npz` files with `--matrix-format scipy_sparse_npz`. The Hamiltonian is supplied with `--input`; an optional generalized-eigenproblem overlap matrix is supplied as a separate file with `--overlap-input`. Dense NumPy `H`/optional `S` NPZ remains the default. Before SciPy loads a sparse archive, QALC requires the exact CSR/CSC member set (`format.npy`, `shape.npy`, `data.npy`, `indices.npy`, `indptr.npy`), rejects duplicate or unexpected members, and applies `--max-uncompressed-bytes` to each archive.

Regression coverage includes CSR H with CSC S, preservation of generalized `H c = E S c`, rejected unexpected archive entries, and rejected archives over the expanded-size limit. All four Python 3.10–3.13 jobs passed **377 tests, 15 optional skips** in [run 48335403482](https://github.com/AgentZarif/QALC/actions/runs/48335403482). Live Kwant/PythTB/Wannier90/WannierBerri and package-build passed; Ubuntu and Windows package portability passed. The macOS portability job was still queued at the time of this record.


## QALC 2.0 sparse NPZ and Matrix Market import — 2026-12-10

The generic matrix CLI now accepts three formats: dense NumPy NPZ with H and optional S (existing default); separate SciPy CSR/CSC NPZ files for sparse H and optional S; and Matrix Market coordinate `.mtx` files for H and optional S. Sparse NPZ archives are preflighted for their exact five standard CSR/CSC members, duplicate/unexpected members and expanded-size limits. Matrix Market files are checked for the coordinate banner, allowed field/symmetry, square dimensions, file-size limit and a conservative declared-entry budget before SciPy parses them. Dense Matrix Market array format is intentionally rejected. Every accepted H/S pair is then passed to the same QALC matrix validation and generalized-eigenproblem path.

Runnable examples `examples/scipy_sparse_matrix_cli_quickstart.py` and `examples/matrix_market_cli_quickstart.py` create H/S input files and metadata. End-to-end tests generate the files, import a `.qalc` bundle, reload it and evaluate the generalized eigenpairs. Additional tests cover sparse H without S, malformed/oversized inputs, and unsupported Matrix Market array format.

All twelve jobs passed in [GitHub Actions run 48473088743](https://github.com/AgentZarif/QALC/actions/runs/48473088743). Python 3.10–3.13 each ran **383 tests, OK (skipped=15)**. The live Kwant, PythTB, Wannier90 and WannierBerri checks passed. Ubuntu, Windows and macOS each built and installed the wheel and source distribution and completed dense NPZ, sparse CSR/CSC NPZ and Matrix Market H/S CLI import/evaluate round trips.

Package version remains 1.0.0 and `.qalc` schema remains version 2.
## QALC 2.0 matrix export and complex-matrix interoperability — 2026-12-11

The installed CLI now exports validated `.qalc` bundles as dense NumPy H/S NPZ, separate SciPy CSR NPZ H/optional-S files, or Matrix Market coordinate H/optional-S files. Generalized bundles cannot be exported through separate-file formats without an explicit `--overlap-output`; this prevents accidental loss of the overlap matrix. Dense exports use a configurable pre-allocation byte budget. An optional JSON sidecar retains source metadata and identifies auxiliary arrays that remain in the original bundle.

Round-trip tests cover dense, sparse and Matrix Market H/S export followed by re-import, metadata-sidecar preservation, overlap-loss prevention and dense-memory guards. Complex Hermitian Hamiltonians and positive-definite complex overlap matrices are covered by Matrix Market import and sparse NPZ/Matrix Market export tests. All twelve jobs passed in [run 48807700564](https://github.com/AgentZarif/QALC/actions/runs/48807700564): each Python 3.10–3.13 job ran **386 tests, OK (skipped=15)**; live Kwant, PythTB, Wannier90 and WannierBerri checks passed; package build and Ubuntu/Windows/macOS wheel/source-distribution export round trips passed.

The latest branch-head [run 48807700564](https://github.com/AgentZarif/QALC/actions/runs/48807700564) passed all twelve jobs, including the complex-valued dense NPZ round trip: all four Python-version suites ran 386 tests (15 optional skips), the live upstream provider checks passed, and wheel/source-distribution export checks passed on Ubuntu, Windows and macOS.

Generic matrix export does not retain provider-specific source snapshots, geometry or auxiliary observables. Keep the original `.qalc` bundle when those features are required. Package version remains 1.0.0 and `.qalc` schema version remains 2.
## QALC 2.0 independent TBmodels cross-reader validation — 2026-12-11

A dedicated optional job installs TBmodels 1.4.3 and compares it with QALC using two Git-blob-pinned Wannier90 datasets. TBmodels is used only by this live test; it is not a QALC runtime dependency. The test calls TBmodels' `Model.from_wannier_files` with the silicon HR file and with the CrI3 HR+WSVEC pair, then compares both full complex `H(k)` matrices and eigenvalue spectra against QALC at six generic reduced-coordinate k-points per dataset. The comparison uses the Wannier-gauge Hamiltonian convention selected explicitly in TBmodels.

Results:
- Silicon, 8 Wannier orbitals: maximum absolute matrix difference `4.4409111567e-15` eV; maximum eigenvalue difference `7.1054273576e-15` eV; maximum relative Hermiticity residual `2.17e-16`.
- CrI3, 56 spinor Wannier functions with WSVEC: maximum absolute matrix difference `3.55271370824e-15` eV; maximum eigenvalue difference `1.24344978758e-14` eV; maximum relative Hermiticity residual `2.46e-16`.

Both tests passed in the dedicated `live-tbmodels` job of [run 48816973391](https://github.com/AgentZarif/QALC/actions/runs/48816973391). The separate test environment uses Python 3.11 and NumPy 1.x for compatibility with the pinned external package; this does not restrict QALC's normal NumPy support. This is a cross-reader regression using the same Wannier90 files, not an independent DFT or experimental validation of either material.
