# QALC 2.0.0 — preliminary release audit

**Audit date:** 2026-12-09  
**Audit status:** Development checkpoint; not release approval  
**Package version:** 1.0.0 (unchanged)  
**Target:** 2.0.0 external-model interoperability

This document records the present evidence for the QALC 2.0.0 engineering gates. A passing CI run does not by itself approve a release. The package remains version 1.0.0 until the remaining scientific, interoperability and distribution questions are closed and a final release decision is made.

**Current development validation:** all twelve jobs passed on the latest branch head in [run 48807700564](https://github.com/AgentZarif/QALC/actions/runs/48807700564). Each Python 3.10–3.13 suite ran 386 tests (15 optional upstream skips); all live provider checks passed; and package build plus Ubuntu, Windows and macOS export portability checks passed. Complex Hermitian H and positive-definite complex S are covered in dense NPZ, sparse NPZ and Matrix Market round trips. Package version remains 1.0.0 and `.qalc` schema v2; this is a development checkpoint, not release approval.

## Executive result

The QALC 2.0 interoperability layer includes Wannier90 HR/WSVEC and combined-TB, Kwant, PythTB 2.x, generic H/S matrices, a CLI, and portable model bundles with typed auxiliary arrays. Numeric Wannier90 HR/combined-TB, PythTB and finite Kwant source snapshots are reconstructable with matrix checks. The installed CLI exposes `evaluate` and `export`: evaluate solves stored finite/generalized matrices or reconstructs Wannier90/PythTB source models at new k-points; export writes validated H/S matrices to dense NumPy NPZ, SciPy CSR NPZ, or Matrix Market coordinate files, with explicit overlap-output requirements for separate-file formats and an optional provenance sidecar. All nine jobs passed in [run 48329861781](https://github.com/AgentZarif/QALC/actions/runs/48329861781), including the Python 3.10–3.13 matrix, live Kwant/PythTB/Wannier90/WannierBerri and source/wheel packaging.

The Python 3.10–3.13 regression jobs each report **386 tests run, 15 skipped**. Those optional upstream-specific checks are executed in dedicated live jobs; the Kwant job runs four methods, including reconstruction of a finite graph with nonuniform site orbital counts. The PythTB job runs seven methods, including reconstruction for periodic, finite, mixed-geometry, spinful, parameterized, CLI-bundle and position-assumption cases. The WannierBerri job adds Fe/Te spectral and position-operator comparisons plus the real Te bundle round trip. The package-build job installs both source and wheel distributions in isolated environments and smoke-tests the installed `qalc` command outside the source tree.

The `.qalc` file format is version 2, with typed auxiliary-array members; the loader remains compatible with version-1 bundles. The Python package version remains 1.0.0.

## CLI evaluation of saved external models

The installed `qalc evaluate` command closes the gap between import/inspect and actual use of a saved model. Without `--k-point`, it solves the stored matrix, including generalized H/S bundles. With a new reduced-coordinate k-point, it reconstructs a numeric Wannier90 HR/combined-TB or PythTB source model and evaluates the new Bloch Hamiltonian. Combined-TB reports the three Cartesian position-operator component norms at the requested k-point. The report includes the source energy-unit statement (or explicitly says it was not supplied), basis order, Hermiticity residual, selected eigenvalues, eigensolver method, eigenpair residuals and orthogonality residual. Unsupported finite providers reject `--k-point` rather than treating a finite matrix as periodic. Regression coverage includes a fresh Wannier90 k-point, a bundle-reloaded combined-TB, live PythTB evaluation, stored generalized H/S, and rejection for matrix-only providers.

## Wannier90 real-space source-model snapshots

Wannier90 HR imports now store the complete numeric real-space hopping blocks, R vectors and degeneracy weights in checksummed auxiliary arrays. When a paired WSVEC file is used, the padded per-element translation vectors and counts are retained as typed arrays, including the distinction between active translations and already-applied Wigner-Seitz weights. `reconstruct_wannier90_hr` rebuilds a `Wannier90HR` object and verifies the selected imported matrix before returning it; the restored object can then evaluate H(k) at new reduced-coordinate k-points. Combined `seedname_tb.dat` imports preserve the same HR snapshot plus the lattice vectors and all three Cartesian position-operator arrays. `reconstruct_wannier90_tb` restores that combined numeric model and checks that its position R-vectors and WSVEC arrays agree with the HR snapshot. The regression suite covers ordinary HR, active WSVEC, already-applied WSVEC, combined TB and bundle reload.

These snapshots preserve the numeric Wannier Hamiltonian/position data, not the original Wannierization workflow, input deck, upstream executable settings or unrelated calculation artifacts. The live silicon/LaCoO3/Fe/Te references and independent-reader comparisons continue to validate the provider adapters separately.

## PythTB numeric source-model snapshots

For PythTB 2.x models that expose the public numeric `onsite` and `hoppings` properties and required lattice descriptors, QALC stores onsite energies, hopping amplitudes, orbital pairs, full-real-space-dimension displacement vectors, lattice vectors, reduced orbital positions and periodic directions. Components along open directions are required to be zero. Spinful 2×2 hopping blocks are retained. Parameterized models are copied through `with_parameters(**params)` and materialized numerically; original callables and Python source are never serialized. The public `assume_position_operator_diagonal` flag is preserved and restored so a reconstructed model does not silently change that declared assumption.

`reconstruct_pythtb_model` rebuilds the numeric Hamiltonian model using the optional PythTB 2.x dependency and checks that the selected matrix reproduces the stored QALC Hamiltonian. The seven live PythTB checks cover periodic, finite, mixed open/periodic, spinful, parameterized, CLI-bundle and position-assumption cases. Incomplete or unresolved source data fall back to explicit matrix-only status. This is not a complete clone of the upstream object: user code, callable definitions and separately attached position-operator/observable matrices are not preserved.

## Kwant finite-graph source-model snapshots

For finalized Kwant systems exposing the public finite `sites` sequence and each site's Cartesian `pos`, QALC stores the positions in a typed auxiliary array alongside the site-ordered Hamiltonian and per-site orbital counts. The `reconstruct_kwant_system` API rebuilds a generic finite Kwant graph using these positions, onsite blocks and intersite hopping blocks from the imported Hamiltonian. It verifies that the reconstructed matrix matches the saved Hamiltonian and supports nonuniform orbital counts. The four live Kwant tests cover a one-orbital chain, CLI bundle import/reconstruction, ordinary multi-orbital sites, and nonuniform 1/2-orbital sites.

This reconstructs the finite-region single-particle graph, not a byte-for-byte Kwant clone. Original site-family identity, lattice primitive vectors, translational symmetries, executable site tags, attached leads and user-defined functions are not restored. Family names, tag representations and lead count are provenance only. If public site geometry is unavailable, the adapter records an explicit matrix-only fallback. Run [48071498788](https://github.com/AgentZarif/QALC/actions/runs/48071498788) passed all four live tests and all nine workflow jobs.

## Additional Wannier90 validation: Wigner-Seitz vector mapping

The pinned LaCoO3 tutorial has `use_ws_distance=.true.` and supplies `lco_wsvec.dat` alongside its HR and 371-point band path. QALC reads per-`(R,m,n)` superlattice translations and evaluates each element using the Fourier phase average over `R+T), divided by both the HR degeneracy and the shift multiplicity. It recognizes `write_ndegen_applied=.true.` and avoids applying translations twice. The real reference passes with maximum absolute band error 2.42905052357e-05 eV, Hermiticity residual 8.9e-17, eigenpair residual 2.23e-17 and maximum imaginary component 5.53e-16. The silicon reference also passes with maximum absolute band error 1.45211321421e-05 eV.

The two live band references, the real-material Fe combined-TB check, the CLI WSVEC bundle-import path, the Python quickstarts, the 362-test Python 3.10–3.13 matrix and the packaging checks passed in [run 47794883913](https://github.com/AgentZarif/QALC/actions/runs/47794883913).

## Wannier90 combined TB parser and auxiliary data

The official `seedname_tb.dat` format combines three Cartesian lattice vectors (Angstrom), the Hamiltonian real-space blocks, and the x/y/z position-operator real-space blocks; the official writer documents the combined data in Angstrom and eV. QALC validates the dimensions and R-vector ordering between the two operator sections, evaluates the selected Bloch Hamiltonian and position operators, and can apply a matching WSVEC file to both interpolations.

The `.qalc` v2 bundle stores the lattice vectors in JSON provenance and the position matrices, position R vectors, and (when used) WSVEC shift vectors/counts as typed checksummed auxiliary arrays. Version-1 `.qalc` bundles remain readable.

Validation currently uses synthetic fixtures following the official Wannier90 writer layout, plus API, CLI, bundle round-trip and quickstart execution tests. The parser is now also checked against the pinned upstream real-material `Fe_tb.dat` file from the [Wannier tutorials snapshot](https://github.com/wannier-developers/wannier-tutorials/blob/1ea0739ca792092de14d492fe035a7f251c5f8d6/2022_05_Trieste/DAY2_WBERRI/advanced/symmetrization/Fe_data/Fe_tb.dat). The companion [Fe.win input](https://github.com/wannier-developers/wannier-tutorials/blob/1ea0739ca792092de14d492fe035a7f251c5f8d6/2022_05_Trieste/DAY2_WBERRI/advanced/symmetrization/Fe_data/Fe.win) sets `spinors = T` and `write_tb = True`. The file is pinned by Git blob `c8dd2b86d14e2910e03c2084582b7eb011bcff56`; QALC checks its 18 Wannier functions, 27 R vectors, lattice and fixed Gamma-point matrix elements. A dedicated CI job also reads this same file with WannierBerri 26.11 and compares all 18 raw eigenvalues at 37 points sampled from the matching `Fe.win` path. The maximum QALC–WannierBerri band-energy difference is 6.03961325396e-14 eV; the maximum difference between their weighted real-space hopping arrays and between directly interpolated Bloch matrices is zero at the reported precision. The largest raw Hermiticity residual is 7.1607233461e-15 eV. This is an independent-reader interoperability check on the same Wannier model, not an independent DFT/experimental validation of the material. A second live test compares all three position-operator components in convention II. Its real-space arrays match at printed precision, the raw Bloch position matrices agree within 5.55111773712e-16 Angstrom, and the Hermitian-projected matrices agree within 5.55111512313e-16 Angstrom. QALC's inferred Wannier centres match the WannierBerri default conversion at printed precision, and the convention-I Bloch matrices agree within 2.72351585728e-16 Angstrom. The same dedicated job now checks the pinned tellurium combined-TB model (24 Wannier functions, 195 R vectors, 37 path points): real-space position matrices match at printed precision; raw and Hermitian-projected Bloch matrices agree within 5.3291e-15 Angstrom; inferred centres match at printed precision; and convention-I Bloch matrices agree within 2.7756e-15 Angstrom. The Te raw convention-II anti-Hermitian residual reaches 0.805682698403 Angstrom. The same spinor-enabled Te file's Hamiltonian interpolation is independently checked at 37 path points: weighted real-space hopping matrices match at printed precision, Bloch matrices agree within 9.76998110138e-15 eV, and 24 band energies agree within 1.86517468137e-14 eV. The Te reference Hamiltonian Hermiticity residual is zero at the reported precision. A live `.qalc` serialization test saves and reloads this same Te model, verifies its Hamiltonian, lattice metadata, 195 R vectors and complete `(195, 3, 24, 24)` position array (5,391,360 uncompressed bytes), and produces a 5,101,877-byte bundle. These Fe/Te results are independent-reader checks on shared Wannier models, not independent DFT or experimental benchmarks.

See [Wannier90 `write_tb` parameter documentation](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/parameters/) and [file-format documentation](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/files/).

## Combined Wannier90 TB + WSVEC interpolation validation

A pinned example_tb.dat/example_wsvec.dat pair from mathunje/sbewh at commit 0f40ca05262372d1fee0851c3c9e9e9518d64f2e is fetched and Git-blob-verified in the live Wannier90 job. The fixture contains 2 Wannier functions, 21 folded R vectors and pair-specific Wigner-Seitz translations. Its material identity is not established; this is a real-format external test fixture, not a claimed material benchmark.

QALC's Hamiltonian and three position components are compared at 7 generic k-points against a separately constructed R+T real-space expansion with the same per-element degeneracy/shift-multiplicity weights. Maximum differences are 8.88224096745e-16 eV for H, 9.11891567444e-16 Angstrom for raw position matrices, and 8.881784197e-16 Angstrom for Hermitian-projected position matrices. The raw position sum has an anti-Hermitian residual up to 0.108946281 Angstrom. The expansion follows the algorithm implemented in the fixture repository's C++ w90_calcRealSpaceOperators; the QALC test uses its own Python reference expansion rather than linking that library.

The test also derives a write_ndegen_applied=true expanded TB file from the pinned pair and confirms that its informational WSVEC file is not reapplied: at 4 k-points, the maximum H and raw position differences are 8.8906901101e-16 eV and 8.881784197e-16 Angstrom. A .qalc round trip preserves the original WSVEC shifts/counts and position arrays. All nine jobs passed in [run 47858334039](https://github.com/AgentZarif/QALC/actions/runs/47858334039).
## Release-gate assessment

| Gate | Current assessment | Evidence and remaining boundary |
|---|---|---|
| At least two documented real external workflows | **Passed for current scope** | Real finite-system imports with Kwant; periodic/finite model imports with PythTB; two pinned Wannier90 HR band references (silicon and LaCoO3 with WSVEC); and a real Fe combined-TB parser plus independent WannierBerri 26.11 spectral cross-check. |
| Explicit basis, units, parameters and missing metadata | **Passed with stated limitations** | Adapters record source basis ordering, units where defined, parameters and explicit omissions. QALC does not invent source metadata. PythTB unit-cell lattice/orbital descriptors are retained; full hopping and finite-cut serialization is not. |
| Reject malformed or invalid imports without silent repair | **Passed for implemented paths** | Wannier90 parser guards, Hermiticity checks, generalized H/S validation, bundle schema/hash/size checks, and NPZ ZIP-member/expanded-size preflight are tested. |
| Real-material typed-array bundle round trip | **Passed for pinned Te model** | The Te `.qalc` archive reloads the 24×24 Hamiltonian, Cartesian lattice metadata, 195 R vectors and `(195, 3, 24, 24)` complex position array. The array is 5,391,360 uncompressed bytes; the complete bundle is 5,101,877 bytes. |
| Combined TB WSVEC Hamiltonian and position interpolation | **Passed for pinned external fixture pair** | Folded-grid QALC interpolation agrees with a separate R+T Fourier reference for H and all three position components at 7 k-points; write_ndegen_applied=true is checked separately to prevent double application. Not a DFT/experiment comparison. |
| Independent matrix/spectrum reference checks | **Passed for current fixtures** | Silicon: 8 bands at 190 k-points, max energy error 1.45211321421e-05 eV; LaCoO3/WSVEC: 1 band at 371 k-points, max energy error 2.42905052357e-05 eV, Hermiticity residual 8.9e-17, eigenpair residual 2.23e-17. Fe: 18 raw bands at 37 points compared against WannierBerri 26.11, max energy difference 6.03961325396e-14 eV; weighted real-space and directly evaluated Bloch matrices match at printed precision. The Fe result is an independent-reader cross-check on the same Wannier model, not an external DFT/experimental reference. Te adds a 24-band, 37-point spectral check with maximum Bloch-matrix difference 9.76998110138e-15 eV and maximum band-energy difference 1.86517468137e-14 eV; this too is an independent-reader check on the same Wannier model, not an external DFT/experimental reference. PythTB matrices are compared with the upstream API; Kwant matrices/spectra with analytic references. |
| Bloch position-operator interoperability | **Passed for pinned Fe and Te models** | All 3 Cartesian position components compare in convention II. Real-space operator blocks match the independent WannierBerri reader at printed precision; raw Bloch sums agree within 5.55111773712e-16 Angstrom; Hermitian-projected Bloch matrices agree within 5.55111512313e-16 Angstrom. The raw sum's anti-Hermitian residual reaches 0.138875428406 Angstrom; QALC now projects onto the Hermitian part by default and retains `hermitian=False` for raw diagnostics. Its opt-in convention-II to convention-I conversion also matches WannierBerri within 2.72351585728e-16 Angstrom. |
| Preserve QALC 1.0 regression behavior | **Passed in current CI matrix** | Unified runner reports 362 tests. Python 3.10, 3.11, 3.12 and 3.13 jobs all passed. Ten optional upstream checks are run separately; the dedicated WannierBerri job additionally checks Fe/Te spectra, Fe/Te position matrices and real Te bundle serialization. |
| Python API and user documentation state physics boundaries | **Passed for current documented features** | CLI, external integration, bundle and roadmap docs distinguish matrix import from reconstruction of source models or automatic topology computation. QALC is not represented as a DFT/Hartree–Fock package. |
| Build source and wheel distributions | **Passed** | CI built one `qalc_research_prototype-1.0.0.tar.gz` and one `qalc_research_prototype-1.0.0-py3-none-any.whl`. |
| Verify packaged file contents | **Passed for checked files** | The sdist contained 326 entries, including the CLI, integration modules, tests, documentation and runnable examples. The wheel contained 45 entries, including the CLI and runtime integration/bundle modules. |
| Install and execute the built wheel | **Passed on CI Python 3.12 / Ubuntu** | Wheel was installed into a fresh virtual environment. The installed `qalc --version`, `--help`, `models --json`, `import --help` and `inspect --help` commands ran outside the source tree; installed module imports passed. |
| Install and execute from the built sdist | **Passed on CI Python 3.12 / Ubuntu** | The sdist was installed with pip into the same isolated environment, which built and installed the package from source. The installed `qalc` version, model list, import/inspect help and runtime module imports passed outside the source tree. |

## Implemented software surface

### External Hamiltonian import

- **Wannier90:** strict `seedname_hr.dat` and combined `seedname_tb.dat` parsing, reduced-coordinate Bloch evaluation, optional `seedname_wsvec.dat` per-element translation averaging for both H and position matrices, double-application avoidance for `write_ndegen_applied=.true.`, and Hermiticity validation. The TB adapter preserves Angstrom lattice vectors and all three position-operator components.
- **Kwant:** finalized finite-system sparse-matrix import, retaining site-order orbital multiplicities and caller parameters.
- **PythTB 2.x:** one periodic Bloch matrix or a finite zero-dimensional matrix per call; public unit-cell geometry and spin descriptors are copied into JSON provenance where exposed by the model.
- **Generic matrix:** dense `H` with optional overlap `S), retaining the generalized eigenproblem `H c = E S c` when supplied.

PythTB and Kwant remain optional upstream dependencies. Their CLI routes use a user-provided Python model factory. Factory code runs in the user's Python process and is not sandboxed; the CLI documentation warns users to load only trusted source files.

### Portable model bundles

The `.qalc` v2 ZIP format stores a sparse CSR Hamiltonian, optional overlap matrix, JSON metadata, source validation record, typed auxiliary arrays and SHA-256 checksums. The loader remains compatible with v1. Load-time checks reject unexpected/duplicate members, unsupported schema versions, oversized archives/arrays, checksum mismatches, shape/dtype mismatches and invalid Hermitian matrices.

### Command line

The installed `qalc` command exposes `models`, `run`, `serve`, `import`, `inspect` and `evaluate`. The importer supports Wannier90, PythTB, Kwant, dense NumPy `H`/optional `S` NPZ files, separate SciPy CSR/CSC NPZ files, and Matrix Market coordinate files for sparse `H` and optional `S`. `evaluate` solves the stored finite/generalized matrix or evaluates reconstructable Wannier90/PythTB source models at a new k-point. Dense NPZ inputs are preflighted before NumPy loads arrays; sparse SciPy NPZ inputs are checked for exact CSR/CSC members, duplicates and unexpected entries; Matrix Market inputs are checked for coordinate format, square dimensions, file size and declared entry budget before parsing. The default archive/file limit is 256 MiB per input.

## Wannier90 overlap interpretation

The official Wannier90 methodology forms Wannier functions from Bloch states using a unitary `U(k)` transformation. The standard `seedname_hr.dat` therefore supplies Hamiltonian matrix elements in the Wannier-function basis; the QALC importer treats it as an ordinary Hermitian eigenproblem and does not attach a separate overlap matrix. The documented `seedname.mmn` contains overlaps between cell-periodic Bloch states at neighboring k-points for the Wannierization procedure, while `seedname.r.dat` contains position-operator matrix elements. Neither is a generalized-eigenproblem `S(k)` matrix, and the official file-format reference does not document a `seedname_sr.dat` output. See [Wannier90 methodology](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/methodology/), [files](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/files/) and [post-processing](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/postproc/). The unit-level and live silicon-reference tests also assert that the imported HR Hamiltonian carries no separate overlap matrix; all eight jobs passed in [run 47773260966](https://github.com/AgentZarif/QALC/actions/runs/47773260966), with 337 Python 3.13 tests (8 optional skips) and the reference residuals unchanged.

## Matrix export development status

The current draft adds `qalc export bundle.qalc` for:
- Dense NumPy NPZ with H and optional S together in one file.
- SciPy sparse CSR NPZ H and optional S as separate files.
- Matrix Market coordinate H and optional S as separate files.

For separate-file formats, a generalized bundle cannot be exported unless `--overlap-output` is provided. Dense conversion has a pre-allocation byte budget. Output files are staged before replacement, and existing files require `--overwrite`. An optional JSON sidecar retains source metadata and reports auxiliary arrays that are not exported. Generic matrix files do not retain source-model snapshots, geometry or provider-specific observables; the original `.qalc` bundle remains the authoritative artifact.

The draft adds three CLI regression-test methods covering dense H/S and metadata-sidecar round trips, sparse NPZ/Matrix Market H/S round trips, overlap-loss prevention and dense allocation limits. Complex Hermitian H and positive-definite complex S are included in dense NPZ, sparse NPZ and Matrix Market tests. The full current branch is validated by the 12/12 successful run 48807700564.

## Independent TBmodels cross-reader validation

A separate optional CI job installs TBmodels 1.4.3 and compares its Wannier90 reader and Bloch-Hamiltonian evaluator against QALC on two Git-blob-pinned datasets. The silicon HR model (8 Wannier orbitals) and CrI3 HR+WSVEC model (56 spinor Wannier functions) are checked at six generic k-points each. Full complex H(k) matrices and eigenvalue spectra agree to near floating-point roundoff: silicon maximum absolute matrix/spectrum differences are 4.4409e-15/7.1054e-15 eV; CrI3 maximum absolute matrix/spectrum differences are 3.5527e-15/1.2434e-14 eV.

TBmodels remains test-only, not a runtime dependency or a supported QALC input-provider adapter. Its test job uses Python 3.11 and NumPy 1.x as a compatibility environment for the pinned external package. The cross-reader check verifies parser/interpolation agreement on the same Wannier90 data; it does not validate the accuracy of the underlying DFT/Wannier model against independent physical measurements.

The dedicated `live-tbmodels` job passed both tests in [run 48816973391](https://github.com/AgentZarif/QALC/actions/runs/48816973391). In that expanded 13-job workflow, every completed job is successful; the macOS portability job was queued when this audit entry was prepared.

## Remaining release blockers and limitations

1. **Broader external reference coverage.** Two pinned Wannier90 HR band references (silicon and LaCoO3/WSVEC) pass. The combined-TB Fe model now also passes an independent WannierBerri reader/interpolation/eigenspectrum cross-check at 37 points. This validates adapter agreement on the same input, not agreement with a separate DFT or experimental dataset; broader material and provider coverage remains desirable.
2. **Provider-specific overlap imports, only where applicable.** The standard Wannier90 `seedname_hr.dat` is in the orthonormal Wannier-function basis and does not require a separate generalized-eigenproblem `S` matrix. Wannier90's `.mmn` contains neighboring-k Bloch overlaps used for Wannierization, and `.r.dat` contains position-operator elements; neither is `S`. The current Kwant/PythTB tight-binding adapters likewise do not expose a separate non-orthogonal `S` through their present contracts. The generic QALC H/S importer and bundle already support a genuine overlap matrix when an upstream provider supplies one in the same basis. Future provider-specific overlap support should be added only for a verified non-orthogonal source format/API.
3. **Source-model reconstruction.** Numeric Wannier90 HR/combined-TB models, WSVEC interpolation data and position operators are now serialized and reconstructable at new k-points; the original Wannierization input deck and full upstream workflow artifacts are not cloned. Numeric PythTB onsite/hopping data and unit-cell geometry can be reconstructed, but callable definitions, user code and separately attached position-operator/observable matrices are not preserved. Kwant finite-region graph Hamiltonians and public site positions can be reconstructed, but original site-family identity, lattice primitive vectors, translational symmetries and attached leads are not restored.
4. **Platform coverage.** The expanded workflow passes package build, install, CLI help, module-import and `.qalc` import/evaluate round-trip checks on Ubuntu, Windows and macOS. Run [48473088743](https://github.com/AgentZarif/QALC/actions/runs/48473088743) passed all three platform jobs, including dense NPZ, sparse SciPy CSR/CSC NPZ and Matrix Market coordinate H/S round trips after both wheel and source-distribution installs.
5. **Release engineering review.** A final compatibility audit, version/metadata review, release notes, source/wheel provenance and explicit approval remain necessary.

## Distribution notes

- The wheel currently contains the importable runtime modules and console entry point. The sdist additionally carries the documentation, tests and runnable examples specified by `MANIFEST.in`; the example factory files are not promised as installed wheel data files.
- The distribution built in CI is still version **1.0.0**. No 2.0.0 version bump, tag or release has been made.
- The `.qalc` bundle format is currently version 2, and the loader remains backward-compatible with version-1 bundles. Its schema version is independent of the Python package version.

## Reproduction

From `QALC-1.0.0`:

```bash
python -m pip install --upgrade build
python -m build --sdist --wheel
python test_qalc.py
```

The latest complete cross-platform validation is [QALC 2.0 interoperability run 48473088743](https://github.com/AgentZarif/QALC/actions/runs/48473088743), with all twelve jobs successful and each Python version passing 383 tests. See [TESTED_ENVIRONMENT.md](../TESTED_ENVIRONMENT.md), [ROADMAP_2.0.md](ROADMAP_2.0.md), [EXTERNAL_INTEGRATIONS.md](EXTERNAL_INTEGRATIONS.md), [MODEL_BUNDLE.md](MODEL_BUNDLE.md) and [CLI.md](CLI.md) for protocols and user-facing limitations.
