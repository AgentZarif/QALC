# QALC roadmap: toward 2.0.0 and beyond

**Current stable baseline:** 1.0.0  
**Near-term product goal:** QALC 2.0.0  
**Roadmap status:** recovered high-level direction; detailed release gates below are an explicit working specification and may be revised as adapters are tested.

## The direction we had agreed on

The long-term sequence was:

| Milestone | Intended direction | Status |
|---|---|---|
| 1.0.0 | Stable finite-system numerical engine: Hamiltonians, propagation, topology diagnostics, research sweeps, validation and reproducibility | Released |
| 1.5.x | Consolidate and broaden reliable topology/model support without overstating physical scope | Capabilities partially landed in the 1.0.0 line; keep as a maintenance/stabilization track rather than a separate release promise |
| 2.0.0 | External physics interfaces: bring Hamiltonians and model data from established physics software into QALC with basis, units and provenance preserved | Active goal |
| 3.0.0 | Reproducible workflow automation: parameter studies, job orchestration, experiment manifests, structured outputs and restartable runs | Future |
| 4.0.0 | Advanced mathematical/topological verification: stronger symmetry, index, spectral-flow and invariant checks with explicit domains of validity | Future |
| 5.0.0 | Constrained hypothesis generation: suggest candidate models/conjectures only when their assumptions and numerical tests are executable | Future |
| 6.0.0 | Integrated research platform connecting model ingestion, verified computation, reproducibility and carefully bounded hypothesis workflows | Long-term |

The high-level sequence is the remembered direction. The concrete acceptance gates and ordering in the remainder of this document are the engineering plan being made explicit now, not claims that every detail was previously finalized.

## QALC 2.0.0 — external-model interoperability

### Objective

Make QALC useful with Hamiltonians created outside QALC. A researcher should be able to ingest an external finite or Bloch Hamiltonian, retain its basis and parameter context, run QALC validation/eigensolver/topology tools where mathematically applicable, and export enough provenance to reproduce the import.

This is an interoperability release, not a self-consistent ab-initio release. QALC 2.0.0 will not claim to implement DFT, Hartree–Fock, pseudopotentials, Wannierization, structural relaxation or material discovery internally.

### Current implementation status — 2026-12-09

- Implemented the external-model layer: strict Wannier90 `seedname_hr.dat` parsing with optional `seedname_wsvec.dat` Wigner-Seitz translations; combined `seedname_tb.dat` parsing with lattice vectors and the three Cartesian position-operator matrices; Wannier90 HR/combined-TB numeric source snapshots that reconstruct real-space H(R), WSVEC data and, for combined TB, position-operator arrays; Kwant finalized finite-system import with numeric finite-graph snapshots and reconstruction when public site positions are available; PythTB 2.x import with numeric source-model snapshots when documented source properties are available; and generic finite-matrix import with optional non-orthogonal overlap matrices, including dense NumPy H/S NPZ, separate SciPy CSR/CSC NPZ inputs, and Matrix Market coordinate H/optional-S files.
- Wannier90 WSVEC corrections are element-specific and apply to both Hamiltonian and TB position-operator interpolation. The reader respects `write_ndegen_applied=.true.`, caps each element at eight shifts, caps the total by default at 1,000,000 shifts, and limits WSVEC file size to 256 MiB by default.
- Implemented QALC model-bundle format v2: sparse Hamiltonian and optional overlap persistence, typed checksummed auxiliary arrays, JSON metadata, source validation, strict archive/schema/size checks, and load-time matrix revalidation; v1 bundles remain readable. Wannier90 HR/TB bundles preserve real-space Hamiltonian blocks, R vectors, degeneracy weights and optional per-element WSVEC translations; combined TB additionally preserves lattice vectors and all three position-operator components. `reconstruct_wannier90_hr` and `reconstruct_wannier90_tb` restore numeric models for evaluating additional k-points. PythTB bundles preserve numeric onsite/hopping terms, orbital pairs, full-dimensional displacement vectors, unit-cell geometry and the position-operator diagonal-assumption flag; `reconstruct_pythtb_model` rebuilds and verifies the numeric Hamiltonian. Kwant bundles preserve public Cartesian site positions and can rebuild a generic finite-region graph with nonuniform orbital counts; original lattice generators, site-family identity and leads are not restored.
- Implemented the installed `qalc` command with `models`, `run`, `serve`, `import`, `inspect`, `evaluate`, and `export`. `evaluate` solves the stored finite/generalized matrix or reconstructs Wannier90 HR/TB and PythTB source models to evaluate new k-points, reporting units/basis context and eigensolver residuals. Import providers include Wannier90 HR, Wannier90 combined TB, PythTB 2.x, Kwant, dense NumPy `H`/optional `S`, separate SciPy CSR/CSC NPZ `H`/optional `S` inputs, and Matrix Market coordinate `H`/optional `S` files. PythTB and Kwant use trusted user-supplied Python model factories; factory code executes in the user's process and is not sandboxed.
- The unified runner registers **386 tests**. Fifteen optional upstream-specific checks are skipped in the dependency-light Python 3.10–3.13 matrix and executed in dedicated live jobs: four Kwant, seven PythTB, and four Wannier90 methods. Unit tests cover HR/TB source snapshot reconstruction at new k-points, WSVEC preservation/budget checks, CLI evaluation of stored generalized matrices plus new Wannier90/PythTB k-points, dense/sparse/Matrix Market H/S import and export round trips, provenance sidecars, overlap-loss and dense-allocation guards, and complex Hermitian H/positive-definite S fixtures. The Kwant tests cover finite graph reconstruction, including nonuniform orbital counts; PythTB tests cover periodic, finite, mixed open/periodic, spinful, parameterized, CLI-bundle and position-assumption reconstruction. A separate live job runs the independent WannierBerri 26.11 Fe and Te spectral and position-operator cross-checks.
- Two pinned official Wannier90 band-reference comparisons pass: silicon (8 bands, 190 k-points; max absolute band error 1.45211321421e-05 eV) and LaCoO3 with WSVEC (1 band, 371 k-points; max error 2.42905052357e-05 eV; max Hermiticity residual 8.9e-17; max eigenpair residual 2.23e-17). The pinned real Fe `Fe_tb.dat` supplies an additional 18-Wannier-function, 27-R-vector model and is checked against WannierBerri 26.11 on 37 points from its matching `Fe.win` path: the maximum raw band-energy difference is 6.03961325396e-14 eV, the weighted real-space hopping matrices and directly evaluated Bloch matrices match at printed precision, and the maximum raw Hermiticity residual is 7.1607233461e-15 eV. Live Kwant 1.5.0 and PythTB 2.0.2 checks compare against analytic/upstream matrices and spectra. The same Fe file also validates all three position-operator components: real-space matrices match the independent reader exactly at printed precision, raw Bloch matrices agree within 5.55111773712e-16 Angstrom, and Hermitian-projected Bloch matrices agree within 5.55111512313e-16 Angstrom. QALC's default position interpolation now applies that Hermitian projection; `hermitian=False` exposes the raw Fourier sum. QALC also infers the Cartesian Wannier centres from the onsite R=0 block and provides `convention_ii_to_i=True`; the inferred centres match WannierBerri at printed precision and the convention-I Bloch matrices agree within 2.72351585728e-16 Angstrom. The pinned Te combined-TB model adds a second position-operator reference: 24 Wannier functions, 195 R vectors and 37 path points; real-space matrices match at printed precision, raw and Hermitian-projected Bloch matrices agree within 5.3291e-15 Angstrom, inferred centres match at printed precision, and convention-I matrices agree within 2.7756e-15 Angstrom. Its raw convention-II anti-Hermitian residual reaches 0.805682698403 Angstrom, so the raw and projected outputs remain explicitly distinct. The same spinor-enabled Te file's Hamiltonian test compares all 24 bands at 37 points: weighted real-space hopping matrices match at printed precision, Bloch Hamiltonian matrices agree within 9.76998110138e-15 eV, and band energies agree within 1.86517468137e-14 eV. A real Te `.qalc` bundle round trip also preserves the 24-dimensional Hamiltonian, lattice metadata, all 195 R vectors and the full `(195, 3, 24, 24)` position array (5,391,360 uncompressed bytes); the complete archive is 5,101,877 bytes.
- A dedicated optional `live-tbmodels` job pins TBmodels 1.4.3 and independently reads the same Git-blob-pinned silicon HR and CrI3 HR+WSVEC source files. At six generic k-points per dataset, QALC and TBmodels agree on full complex Bloch matrices and eigenvalues: maximum matrix/spectrum differences are 4.4409e-15/7.1054e-15 eV for silicon and 3.5527e-15/1.2435e-14 eV for CrI3. This test-time cross-check does not add TBmodels as a runtime dependency and is explicitly not an independent physical-accuracy benchmark.
- The Wannier90 TB parser is exercised with synthetic writer-layout fixtures and the pinned upstream Fe and Te real-material seedname_tb.dat files, including lattice vectors, Hamiltonian blocks, position blocks, R-order validation, optional WSVEC corrections, CLI bundle round trips and the runnable Python quickstart. A separate pinned external combined-TB/WSVEC fixture checks all three position components under pair-specific R+T expansion and verifies that write_ndegen_applied=true is not applied twice. This WSVEC fixture is a file-format/interpolation check with no established material identity; it is not a material-accuracy benchmark. The Fe/Te spectral and Fe/Te position checks are independent-reader interoperability regressions on shared Wannier models, not independent DFT or experimental accuracy benchmarks. WannierBerri's default Energy tabulator groups near-degenerate bands within its 1e-4 eV threshold; QALC's comparison explicitly sets that threshold to zero to compare individual eigenvalues, while the default group-average shift is reported separately.
- Pinned combined-TB/WSVEC interpolation results: at 7 generic k-points, the QALC folded-grid Hamiltonian agrees with an independent R+T real-space Fourier sum within 8.88224096745e-16 eV; raw position matrices agree within 9.11891567444e-16 Angstrom; and Hermitian-projected position matrices agree within 8.881784197e-16 Angstrom. The raw position sum's anti-Hermitian residual reaches 0.108946281 Angstrom. A derived write_ndegen_applied=true expanded-output test confirms no double application: at 4 k-points, H agrees within 8.8906901101e-16 eV and raw positions within 8.881784197e-16 Angstrom. The source TB+WSVEC bundle round trip also passes.
- Matrix NPZ imports preflight ZIP members and expanded size (256 MiB default). The WSVEC parser checks file bytes and shift budgets before allocating translation groups. Runnable PythTB, Kwant, NumPy H/S, Wannier90 HR/WSVEC and Wannier90 TB examples are included.
- Source and wheel packaging pass on Ubuntu, Windows and macOS in a dedicated GitHub Actions matrix. Each OS builds both distributions, installs the wheel and source archive, verifies installed module imports, runs CLI help and completes a real `.npz` → `.qalc` → `qalc evaluate` round trip outside the source tree. Linux additionally verifies archive contents and distribution entry counts.
- All twelve jobs passed in the latest branch-head [GitHub Actions run 48807700564](https://github.com/AgentZarif/QALC/actions/runs/48807700564). Python 3.10–3.13 each report 386 tests, OK (skipped=15); all live Kwant, PythTB, Wannier90 and WannierBerri checks passed. Ubuntu, Windows and macOS portability jobs built and installed wheel and source distributions, then exercised dense NPZ, sparse SciPy CSR/CSC NPZ and Matrix Market H/S import/evaluate/export round trips. The test fixtures include complex Hermitian H and positive-definite complex S for Matrix Market and sparse NPZ.
- The latest branch-head run 48807700564 also passes the complex dense-NPZ export/re-import test; all twelve jobs completed successfully, including all four Python versions, the live upstream checks, and Ubuntu, Windows and macOS package-portability jobs.
- Remaining release blockers: broader spectral coverage across additional materials/providers; additional provider-specific import formats; and richer provenance/source-workflow reconstruction. Generic H/S export now complements matrix import for dense NumPy NPZ, SciPy CSR NPZ and Matrix Market coordinate files. Its optional JSON sidecar retains provenance metadata, but generic matrix export intentionally does not reconstruct or serialize provider-specific source models or auxiliary observables. Cross-platform wheel/sdist install and CLI smoke tests now pass on Ubuntu, Windows and macOS. Wannier90 HR/TB snapshots restore the numeric Hamiltonian/position data, but do not reproduce the original Wannierization workflow, input deck, upstream executable settings or unrelated calculation artifacts. Kwant finite-region graph reconstruction does not restore original site-family identities, lattice primitive vectors, translational symmetries, attached leads or user functions. PythTB callable definitions, user code and separately attached position-operator/observable matrices are not bundled. The Fe/Te spectral comparisons establish agreement between independent readers of the same Wannier models, not independent physical accuracy. Provider-specific overlap import should be added only for formats that genuinely supply non-orthogonal-basis S; the standard Wannier90 HR output is already in the orthonormal Wannier basis.

### Work packages

**2.0-A — Interchange and metadata contract**

- Define an explicit model-import result carrying the Hamiltonian, source/provider, basis ordering, parameter values, units and validation report.
- Do not infer units, boundary conditions, lattice vectors, orbital centres, spin order or particle-hole conventions when the source does not provide them.
- Preserve overlap matrices when the external provider supplies a generalized problem H c = E S c.
- Keep imports deterministic and dependency-light; optional upstream packages must not become mandatory QALC dependencies.

**2.0-B — First external adapters**

- Wannier90 seedname_hr.dat: parse Wigner-Seitz degeneracies and the complete set of H_mn(R) matrix elements; evaluate H(k) in reduced reciprocal coordinates using the documented Fourier convention; allow QALC validation/eigensolvers on a selected k-point matrix.
- Kwant finalized finite systems: import the system Hamiltonian through its sparse matrix interface and retain the site-order orbital multiplicities and parameter values.
- PythTB 2.x periodic, finite and mixed-geometry imports are implemented; numeric source terms can be snapshotted and reconstructed after materializing scalar parameters. Additional Wannier/DFT-export formats remain candidates, not guaranteed supported adapters.

**2.0-C — User workflow**

- The versioned portable `.qalc` model-bundle format is implemented. It stores the assembled sparse Hamiltonian, optional overlap matrix, metadata, source validation record and checksums; see docs/MODEL_BUNDLE.md.
- The installed `qalc` CLI exposes `import`, `inspect` and `evaluate` in addition to the existing simulation commands. Import supports Wannier90, PythTB, Kwant, dense NumPy H/S NPZ, separate SciPy CSR/CSC NPZ files, and Matrix Market coordinate H/optional-S files; inspect reloads, checks the bundle schema and hashes, reconstructs matrices and reruns validation; evaluate solves stored matrices or evaluates reconstructable Bloch source models at new k-points.
- Import summaries report provider, dimension, overlap presence and validation; inspect reports matrix sparsity, Hermiticity residual, source metadata and explicit omissions. `qalc export` writes validated bundles as dense NumPy NPZ, separate SciPy CSR NPZ H/S files, or Matrix Market coordinate H/S files; separate-file exports require an explicit S destination for generalized problems, and optional JSON sidecars retain provenance while identifying auxiliary arrays not exported.
- CLI regression tests cover matrix H/S and Wannier90 imports, factory loading, bundle inspection and failure handling. Dedicated live tests exercise PythTB and Kwant factory imports against real upstream packages; CI smoke-tests the installed command and its help interfaces.

**2.0-D — Validation and reproducibility**

- Unit tests for malformed/incomplete external files, duplicate records, inconsistent bases and non-finite values.
- Compare imported Bloch Hamiltonians against small hand-computed fixtures and upstream reference calculations.
- Preserve energy/Fourier conventions and degeneracy factors exactly.
- Test on every supported Python version in CI, and run release-package install/CLI smoke tests on Windows, macOS and Linux.
- Keep unsupported observables explicitly undefined instead of guessing from matrix shape.

### 2.0.0 release gate

QALC 2.0.0 is not ready merely because an adapter can read a file. It should ship only when:

1. At least two real external workflows are supported and documented (the first targets are Wannier90 and Kwant).
2. Basis order, units, source parameters and missing metadata are explicit in import results.
3. Import validation catches malformed files and invalid matrices without silent repair.
4. Independent reference fixtures reproduce the same matrices and selected spectra within stated tolerances.
5. Existing QALC 1.0.0 regression behavior remains intact.
6. The Python API and user documentation make the supported and unsupported physics boundaries clear.\n7. Generic matrix export preserves H and optional S across the documented dense/sparse interchange formats and refuses to silently drop S.

## Engineering sequence

1. Complete and review the initial interoperability primitives and Wannier90 importer. **Done.**
2. Add the Kwant adapter and test against a real small finalized system while retaining dependency-light mock tests. **Done.**
3. Implement and test the portable QALC model bundle, including optional overlap storage, integrity checks and provenance. **Done for the current schema and supported metadata.**
4. Add a second Bloch-model adapter (PythTB) after verifying spin and Fourier conventions. **Done for PythTB 2.x periodic, finite, mixed-geometry, spinful and parameterized models, including numeric snapshot reconstruction.**
5. Add CLI import/inspect commands after the Python API and bundle format stabilize. **Done; real PythTB/Kwant CLI factory imports are tested end-to-end.**
6. Prepare the 2.0.0 release audit, packaging checks and compatibility matrix. **Active.**

## Non-goals for 2.0.0

- Do not rename the existing codebase or claim it has become an ab-initio solver.
- Do not implement DFT or Hartree–Fock from scratch.
- Do not infer a topological invariant for an arbitrary imported matrix.
- Do not label a model topological solely because an eigenvalue gap appears open at one finite size or one k-point.
- Do not use AI-generated interpretations as evidence; every report must be traceable to equations, source data and numerical checks.

## Why these adapters

The QALC 0.8 Hamiltonian-core documentation already identifies the missing bridge: model builders, basis metadata, geometry adapters, units and domain-specific observables were outside the original matrix-only layer, and external Wannier/DFT adapters were not yet implemented. The 2.0 objective closes that gap without pretending to replace the upstream electronic-structure or transport tools.
