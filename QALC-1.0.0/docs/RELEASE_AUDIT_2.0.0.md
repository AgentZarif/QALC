# QALC 2.0.0 — release audit

**Audit date:** 2026-12-17  
**Audit status:** Versioned release candidate; final 2.0.0 workflow pending  
**Package version:** 2.0.0 candidate  
**Target:** External-model interoperability

This audit updates the earlier development checkpoint using the current implementation, test matrix and release packaging. Do not create the v2.0.0 tag or publish a GitHub release until the workflow triggered by the versioned 2.0.0 commit passes all jobs and verifies the 2.0.0 wheel and source distribution.

## Current release-candidate evidence

The immediately preceding full development checkpoint was commit [f621098](https://github.com/AgentZarif/QALC/commit/f621098be2598fbfcaaec99e1e1e76bb95bc7c1d), which passed all 14 jobs in [GitHub Actions run 49986846516](https://github.com/AgentZarif/QALC/actions/runs/49986846516). Its package metadata still reported 1.0.0; the current release-candidate change synchronizes the package version, CLI, API, citation file, version file, regression assertion and publishing helper to 2.0.0. The versioned commit must be checked by a fresh run before release.

### Verified pre-release engineering baseline

- Python 3.10, 3.11, 3.12 and 3.13 each passed 447 tests with 15 expected optional-provider skips.
- The declared minimum-dependency Python 3.10 environment passed the same 447-test suite (15 expected skips).
- Windows and macOS targeted portability jobs each passed 170 tests covering Hamiltonian, integration, bundle, CLI and many-body paths. The complete optional-provider matrix and wheel/sdist installation checks remain Ubuntu-hosted.
- Package-build job produced one source archive and one wheel, verified 335 source-distribution entries and 47 wheel entries, installed both in isolated environments, and completed generalized complex H/S import → evaluate → sparse CSR export → re-import → re-evaluate with eigenvalues preserved within 1e-12.
- Live integration checks passed for Kwant (3 tests), PythTB 2.x (8), Wannier90 (7 across HR/reference and combined-TB/WSVEC suites), WannierBerri (5), and TBmodels (2).
- Optional Quimb integration ran 6 tests (one expected skip because Quimb was installed) and executed the 10-site DMRG-vs-ED benchmark. Energy difference was 4.7734705078e-10, maximum spin-correlation difference 1.9730602707e-9, maximum entanglement-entropy difference 2.2153935908e-8 bits, and DMRG energy variance 2.4880613125e-9.

### 2.0.0 release gates

| Gate | Assessment |
|---|---|
| At least two documented external-model workflows | Passed: Wannier90, PythTB and Kwant are implemented and covered by pinned/live fixtures. |
| Basis, units, parameters and omissions explicit | Passed for documented provider contracts; unsupported data are not guessed. |
| Invalid or malformed inputs rejected | Passed for implemented import and bundle paths, including malformed archives and resource limits. |
| Independent implementation/reference comparisons | Passed for pinned Wannier90 references and WannierBerri/TBmodels/PythTB/Kwant cross-checks, with source-model limitations documented. |
| 1.0.0 regression behavior preserved | Passed: 447 tests on Python 3.10–3.13 and minimum dependencies. |
| Public API and physics scope documented | Passed; this remains an interoperability layer, not DFT/Hartree–Fock. |
| Source and wheel package installation | Passed in the pre-release baseline; must be repeated with version 2.0.0 metadata. |
| Final version metadata, release notes and citation | Updated in the versioned candidate; must be verified by the new package-build job. |
| Versioned release commit CI | Pending. |

The optional many-body preview is outside the 2.0.0 interoperability acceptance contract. It is included as an isolated preview module and is not a release gate for general Hubbard, MPS or PEPS support.

## Historical main-branch evidence — 2026-12-15

**Fully tested main commit:** [`4c93151`](https://github.com/AgentZarif/QALC/commit/4c93151a74d5d501551901e5f8d5f92fe482a0f1)  
**CI result:** [13/13 jobs passed](https://github.com/AgentZarif/QALC/actions/runs/49473445608).  
**Audit scope:** Development checkpoint, not release approval. Package version remains 1.0.0.

The Python 3.10, 3.11, 3.12 and 3.13 regression suites each ran **421 tests** (15 optional checks skipped in the dependency-light matrix). Dedicated live checks passed for Kwant (3), PythTB (8), Wannier90 (7 across the HR/band and combined-TB/WSVEC steps), WannierBerri (5), and TBmodels (2). The package job verified **328 source-distribution entries** and **45 wheel entries**, installed both distributions in isolated environments, and completed generalized-H/S import → evaluate → sparse export → re-import → evaluate from both installations.

TBmodels compared full complex H(k) matrices and eigenvalues at six generic k-points for silicon (8 Wannier functions) and spin-orbit-coupled CrI3 HR+WSVEC (56 spinor Wannier functions, 83 R vectors). Maximum matrix/spectrum differences were 4.4409111567e-15/7.1054273576e-15 eV for silicon and 3.55271370824e-15/1.24344978758e-14 eV for CrI3. These are independent-reader checks of the same input files, not independent DFT or experimental validation.

A dedicated minimum-dependency job passed the full **421-test** suite (15 optional checks skipped) on Python 3.10 with NumPy 1.24.0, SciPy 1.10.0, SymPy 1.12, Matplotlib 3.7.0, FastAPI 0.110.0, Pydantic 2.0.2, Uvicorn 0.27.0.post1, and HTTPX 0.27.0. Pydantic's declared lower bound is now 2.0.2 because FastAPI 0.110.0 excludes versions 2.0.0 and 2.0.1.

Windows and macOS each passed a dedicated Python 3.12 portability job. Each installed QALC in editable mode, smoke-tested the CLI, and passed **144 tests** covering Hamiltonian operations, external adapters, `.qalc` bundle persistence and CLI import/export. This establishes targeted core-path portability. Full optional-provider live checks and standalone wheel/sdist installation tests remain Ubuntu-hosted.

The implemented CLI workflow now comprises:

- `qalc import`: Wannier90 HR/WSVEC and combined TB; PythTB 2.x; Kwant finalized finite systems; generic dense H/S NPZ; SciPy sparse CSR/CSC NPZ; and square coordinate-format Matrix Market H/S.
- `qalc export`: dense NumPy H/S NPZ; separate H and S SciPy sparse CSR NPZ; and separate H and S Matrix Market coordinate files. Export rejects silent overlap loss, checks output-path collisions and source overwrite, requires explicit overwrite, and limits estimated dense H/S allocation. A JSON sidecar can record provenance and note auxiliary arrays that remain only in the `.qalc` source bundle.
- `qalc evaluate`: solve stored finite/generalized matrix bundles or reconstruct supported Wannier90 HR/TB and numeric PythTB snapshots at new reduced-coordinate k-points. Reports include eigenvalues, residuals and orthogonality information.

Source-model snapshots are numeric and deliberately bounded. Wannier90 HR/TB preserve hopping, degeneracy, translation and available position-operator information. PythTB preserves materialized numeric onsite/hopping data and geometry; source callables and symbolic expressions are not serialized. Kwant remains a finalized finite-matrix import: source Python, lead objects, lead modes and translational symmetry are not reconstructed.

Newly saved version-2 `.qalc` bundles include a SHA-256 checksum of the canonical manifest content, excluding the integrity block. It covers model descriptors, provenance metadata, the source-validation record and auxiliary-array declarations. The loader checks the digest when present and retains compatibility with version-1 bundles, earlier version-2 metadata-only checksum bundles, and version-2 bundles without a manifest digest. This unkeyed checksum detects stale or accidental changes; it is not a digital signature or proof of authorship.

The Matrix Market importer normalizes integer-field input to real-valued parsing before invoking SciPy, avoiding duplicate-coordinate `int64` wrap in older SciPy releases. The regression passes on the minimum supported SciPy 1.10.0 and verifies that the source file is unchanged.

**Release decision remains open.** The Windows/macOS jobs establish targeted core-path portability, but the complete optional-provider reference suite and isolated wheel/sdist installation checks remain Ubuntu-hosted. Multi-file export is staged per destination, but several replacements are not one transaction. The source bundle remains the complete artifact because matrix exports omit source snapshots and arbitrary auxiliary arrays. Additional provider/reference coverage and final release engineering review remain part of the 2.0.0 gate. Package version remains 1.0.0; no 2.0.0 tag or release is approved.
## Executive result

The QALC 2.0 interoperability layer now includes Wannier90 HR/WSVEC, the combined Wannier90 TB file, PythTB, Kwant, generic H/S matrices, a CLI, and portable model bundles with typed auxiliary arrays. Nine jobs passed in [run 47858334039](https://github.com/AgentZarif/QALC/actions/runs/47858334039): the Python 3.10–3.13 regression matrix, live Kwant 1.5.0, live PythTB 2.0.2, the silicon and LaCoO3 Wannier90 references, the Fe combined-TB check, the real TB+WSVEC folded/expanded position checks, WannierBerri Fe/Te spectral and position-operator comparisons, and source/wheel packaging checks.

The Python 3.13 regression log reports **362 tests run, 10 skipped**. Those ten optional upstream-specific checks are executed by dedicated CI jobs; the separate WannierBerri job adds Fe/Te spectral comparisons, Fe/Te position-operator comparisons and the real Te bundle round trip. The package-build job verified 326 source-distribution entries and 45 wheel entries, installed the wheel and source archive in isolated environments, and smoke-tested the installed `qalc` executable and runtime imports outside the source tree.

The `.qalc` file format is now version 2, with typed auxiliary-array members; the loader remains compatible with version-1 bundles. The Python package version remains 1.0.0.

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
| Explicit basis, units, parameters and missing metadata | **Passed with stated limitations** | Adapters record source basis ordering, units where defined, parameters and explicit omissions. QALC does not invent source metadata. Numeric PythTB snapshots preserve onsite/hopping amplitudes, orbital pairs, lattice translations, geometry and spin layout, including materialized scalar parameters; arbitrary user callables and symbolic parameter expressions are not serialized. Kwant retains a finalized finite matrix, not source Python, leads or lead modes. |
| Reject malformed or invalid imports without silent repair | **Passed for implemented paths** | Wannier90 parser guards, Hermiticity checks, generalized H/S validation, bundle schema/hash/size checks, and NPZ ZIP-member/expanded-size preflight are tested. |
| Real-material typed-array bundle round trip | **Passed for pinned Te model** | The Te `.qalc` archive reloads the 24×24 Hamiltonian, Cartesian lattice metadata, 195 R vectors and `(195, 3, 24, 24)` complex position array. The array is 5,391,360 uncompressed bytes; the complete bundle is 5,101,877 bytes. |
| Combined TB WSVEC Hamiltonian and position interpolation | **Passed for pinned external fixture pair** | Folded-grid QALC interpolation agrees with a separate R+T Fourier reference for H and all three position components at 7 k-points; write_ndegen_applied=true is checked separately to prevent double application. Not a DFT/experiment comparison. |
| TBmodels independent-reader cross-check | **Passed for two pinned Wannier90 datasets** | Six generic k-points each for silicon (8 Wannier functions) and spin-orbit-coupled CrI3 HR+WSVEC (56 spinor Wannier functions, 83 R vectors). Maximum matrix differences: 4.44e-15 eV and 3.55e-15 eV; maximum spectrum differences: 7.11e-15 eV and 1.24e-14 eV. Same-source cross-reader validation, not independent DFT/experiment. |
| Independent matrix/spectrum reference checks | **Passed for current fixtures** | Silicon: 8 bands at 190 k-points, max energy error 1.45211321421e-05 eV; LaCoO3/WSVEC: 1 band at 371 k-points, max energy error 2.42905052357e-05 eV, Hermiticity residual 8.9e-17, eigenpair residual 2.23e-17. Fe: 18 raw bands at 37 points compared against WannierBerri 26.11, max energy difference 6.03961325396e-14 eV; weighted real-space and directly evaluated Bloch matrices match at printed precision. The Fe result is an independent-reader cross-check on the same Wannier model, not an external DFT/experimental reference. Te adds a 24-band, 37-point spectral check with maximum Bloch-matrix difference 9.76998110138e-15 eV and maximum band-energy difference 1.86517468137e-14 eV; this too is an independent-reader check on the same Wannier model, not an external DFT/experimental reference. PythTB matrices are compared with the upstream API; Kwant matrices/spectra with analytic references. |
| Bloch position-operator interoperability | **Passed for pinned Fe and Te models** | All 3 Cartesian position components compare in convention II. Real-space operator blocks match the independent WannierBerri reader at printed precision; raw Bloch sums agree within 5.55111773712e-16 Angstrom; Hermitian-projected Bloch matrices agree within 5.55111512313e-16 Angstrom. The raw sum's anti-Hermitian residual reaches 0.138875428406 Angstrom; QALC now projects onto the Hermitian part by default and retains `hermitian=False` for raw diagnostics. Its opt-in convention-II to convention-I conversion also matches WannierBerri within 2.72351585728e-16 Angstrom. |
| Preserve QALC 1.0 regression behavior | **Passed on fully tested main commit** | Python 3.10–3.13 each ran 421 tests (15 optional checks skipped). The 13-job run passed live Kwant (3), PythTB (8), Wannier90 (7), WannierBerri (5), and TBmodels (2) checks. |
| Windows/macOS core-path portability | **Passed for targeted suites** | Python 3.12 editable installs, CLI smoke tests and 144 tests each passed on Windows and macOS; optional-provider live checks and wheel/sdist install tests remain Ubuntu-hosted. |
| Minimum supported dependencies | **Passed** | Python 3.10 with NumPy 1.24.0, SciPy 1.10.0, SymPy 1.12, Matplotlib 3.7.0, FastAPI 0.110.0, Pydantic 2.0.2, Uvicorn 0.27.0.post1 and HTTPX 0.27.0 ran all 421 tests (15 optional checks skipped). |
| Python API and user documentation state physics boundaries | **Passed for current documented features** | CLI, external integration, bundle and roadmap docs distinguish matrix import from reconstruction of source models or automatic topology computation. QALC is not represented as a DFT/Hartree–Fock package. |
| Build source and wheel distributions | **Passed** | CI built one `qalc_research_prototype-1.0.0.tar.gz` and one `qalc_research_prototype-1.0.0-py3-none-any.whl`. |
| Verify packaged file contents | **Passed for checked files** | The sdist contained 328 entries, including the CLI, integration modules, tests, documentation and runnable examples. The wheel contained 45 entries, including the CLI and runtime integration/bundle modules. |
| Install and execute the built wheel | **Passed** | The installed wheel completed generalized complex H/S import → evaluate → sparse CSR export → re-import → evaluate; pre/post eigenvalues agree within 1e-12. |
| Install and execute from the built sdist | **Passed** | The isolated source-distribution installation completed the same generalized complex H/S import → evaluate → sparse CSR export → re-import → evaluate cycle; pre/post eigenvalues agree within 1e-12. |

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

The installed `qalc` command exposes `models`, `run`, `serve`, `import`, `inspect`, `evaluate` and `export`. The importer supports Wannier90 HR/combined TB source models, PythTB 2.x source models, finalized Kwant finite systems, dense or sparse NumPy H/S archives, and coordinate-format Matrix Market H/S. Export supports dense NPZ, sparse CSR NPZ and Matrix Market. `evaluate` handles stored matrices and supported reconstructed periodic source models. Generic NPZ inputs are preflighted before NumPy loads the arrays: only `H.npy` and optional `S.npy` are accepted, duplicate/unexpected members are rejected, and expanded size is limited to 256 MiB by default.

## Wannier90 overlap interpretation

The official Wannier90 methodology forms Wannier functions from Bloch states using a unitary `U(k)` transformation. The standard `seedname_hr.dat` therefore supplies Hamiltonian matrix elements in the Wannier-function basis; the QALC importer treats it as an ordinary Hermitian eigenproblem and does not attach a separate overlap matrix. The documented `seedname.mmn` contains overlaps between cell-periodic Bloch states at neighboring k-points for the Wannierization procedure, while `seedname.r.dat` contains position-operator matrix elements. Neither is a generalized-eigenproblem `S(k)` matrix, and the official file-format reference does not document a `seedname_sr.dat` output. See [Wannier90 methodology](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/methodology/), [files](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/files/) and [post-processing](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/postproc/). The unit-level and live silicon-reference tests also assert that the imported HR Hamiltonian carries no separate overlap matrix; the current 10-job main-branch run is recorded above.

## Earlier release-gate assessment — 2026-12-07 (superseded in part by the current checkpoint)

1. **Broader external reference coverage.** Two pinned Wannier90 HR band references (silicon and LaCoO3/WSVEC) pass. The combined-TB Fe model now also passes an independent WannierBerri reader/interpolation/eigenspectrum cross-check at 37 points. This validates adapter agreement on the same input, not agreement with a separate DFT or experimental dataset; broader material and provider coverage remains desirable.
2. **Provider-specific overlap imports, only where applicable.** The standard Wannier90 `seedname_hr.dat` is in the orthonormal Wannier-function basis and does not require a separate generalized-eigenproblem `S` matrix. Wannier90's `.mmn` contains neighboring-k Bloch overlaps used for Wannierization, and `.r.dat` contains position-operator elements; neither is `S`. The current Kwant/PythTB tight-binding adapters likewise do not expose a separate non-orthogonal `S` through their present contracts. The generic QALC H/S importer and bundle already support a genuine overlap matrix when an upstream provider supplies one in the same basis. Future provider-specific overlap support should be added only for a verified non-orthogonal source format/API.
3. **Source-model reconstruction.** A bundle preserves the imported matrix and declared auxiliary arrays, not the full source object. Wannier90 TB lattice vectors and position matrices are retained; PythTB hopping terms, Kwant leads and lead modes, finite cuts, full model geometry and source-specific boundary-condition structures are not comprehensively serialized.
4. **Platform coverage.** The current hosted matrix and packaging smoke test run on Ubuntu. Windows and macOS installation/build compatibility has not been established by this workflow.
5. **Release engineering review.** A final compatibility audit, version/metadata review, release notes, source/wheel provenance and explicit approval remain necessary.

## Distribution notes

- The wheel currently contains the importable runtime modules and console entry point. The sdist additionally carries the documentation, tests and runnable examples specified by `MANIFEST.in`; the example factory files are not promised as installed wheel data files.
- The versioned release candidate now sets the Python distribution, CLI, API, citation metadata and VERSION file to **2.0.0**. The new versioned commit must pass all CI jobs before a v2.0.0 tag or GitHub release is created.
- The `.qalc` bundle format is currently version 2, and the loader remains backward-compatible with version-1 bundles. Its schema version is independent of the Python package version.

## Reproduction

From `QALC-1.0.0`:

```bash
python -m pip install --upgrade build
python -m build --sdist --wheel
python test_qalc.py
```

The hosted CI record is [QALC 2.0 interoperability run 47771840032](https://github.com/AgentZarif/QALC/actions/runs/47771840032). See [TESTED_ENVIRONMENT.md](../TESTED_ENVIRONMENT.md), [ROADMAP_2.0.md](ROADMAP_2.0.md), [EXTERNAL_INTEGRATIONS.md](EXTERNAL_INTEGRATIONS.md), [MODEL_BUNDLE.md](MODEL_BUNDLE.md) and [CLI.md](CLI.md) for protocols and user-facing limitations.
