# QALC roadmap: toward 2.0.0 and beyond

**Current stable baseline:** 1.0.0  
**Near-term product goal:** QALC 2.0.0  
**Roadmap status:** recovered high-level direction; detailed release gates below are an explicit working specification and may be revised as adapters are tested.

## Current release-candidate checkpoint — 2026-12-17

**Latest pre-release implementation commit:** [f621098](https://github.com/AgentZarif/QALC/commit/f621098be2598fbfcaaec99e1e1e76bb95bc7c1d)  
**Pre-release CI:** [14/14 jobs passed](https://github.com/AgentZarif/QALC/actions/runs/49986846516)  
**Pre-release regression:** 447 tests on Python 3.10–3.13 and minimum dependencies (15 expected skips); 170 targeted portability tests each on Windows and macOS.  
**Release candidate:** package, CLI and API version metadata have been synchronized to 2.0.0; the versioned commit's own CI run is required before tagging or publication.

The external-model interoperability gates are satisfied for the documented provider and fixture scope. The release-only work is now version synchronization, final package builds, installation verification, and the versioned CI run. The optional many-body/Quimb integration is an experimental preview and does not expand the 2.0.0 product promise into a general Hubbard/MPS/PEPS solver.

## Historical main-branch checkpoint — 2026-12-12

**Last fully tested feature commit:** [`da7bb1e`](https://github.com/AgentZarif/QALC/commit/da7bb1e3450d4f69b3e19c287c0ff8f2a9754d1c)  
**Current main head:** [`b92b606`](https://github.com/AgentZarif/QALC/commit/b92b606e7d418e401345fb6c0627fb61ca1dd12f) (additional PythTB metadata validation; CI run in progress)  
**CI:** [9/9 jobs passed](https://github.com/AgentZarif/QALC/actions/runs/48981277002)  
**Package version:** 1.0.0 (unchanged); **bundle schema:** v2; **2.0.0:** not released.

The current `main` branch now has these interoperability capabilities:

- **Import:** Wannier90 HR/WSVEC and combined TB; PythTB 2.x; finalized Kwant finite systems; dense NumPy H/S; SciPy sparse CSR/CSC NPZ; and square coordinate-format Matrix Market files. Generic H/S imports preserve a supplied overlap matrix.
- **Export:** dense NumPy H/S NPZ, separate-H/S SciPy sparse CSR NPZ, and separate-H/S Matrix Market coordinate files. The CLI refuses to silently discard S, applies a configurable dense-allocation limit, protects the source bundle, and can emit a JSON provenance sidecar. Auxiliary source arrays remain in the authoritative `.qalc` bundle.
- **Evaluate:** solve stored finite or generalized H/S matrices, or reconstruct serialized periodic Wannier90 HR/TB and numeric PythTB models at new reduced-coordinate k-points. Reports include eigenvalues, eigenpair residuals, orthogonality diagnostics and relevant source context.
- **Source snapshots:** Wannier90 snapshots preserve real-space hopping matrices, R vectors, degeneracies and optional WSVEC translations. Combined TB snapshots additionally preserve lattice and position-operator matrices. PythTB snapshots preserve materialized numeric onsite/hopping data, orbital pairs, lattice translations, geometry and spin layout.
- **Tests:** each Python 3.10–3.13 job ran 412 tests. Dedicated live jobs ran 3 Kwant tests, 7 PythTB tests, 4 Wannier90 HR tests plus 3 combined-TB/WSVEC checks, and 5 WannierBerri comparisons. The package job verified 326 source-distribution entries and 45 wheel entries.

**Boundaries:** PythTB snapshots do not serialize user callables or symbolic expressions; they preserve materialized numeric models only. Kwant imports preserve a finalized finite Hamiltonian, not arbitrary source Python, leads, lead modes or translational symmetries. Matrix exports do not replace the original bundle's source snapshots and auxiliary arrays. Multi-file export replacement is not one filesystem transaction. This workflow has not yet established Windows/macOS packaging compatibility.

This is an engineering checkpoint, not release approval. The earlier 2026-12-07 implementation inventory below is retained as a historical record; its CLI feature list, test count and blocker list are superseded by this checkpoint.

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

### Historical implementation inventory — 2026-12-07 (superseded by the current checkpoint above)

- Implemented the external-model layer: strict Wannier90 `seedname_hr.dat` parsing with optional `seedname_wsvec.dat` Wigner-Seitz translations; combined `seedname_tb.dat` parsing with lattice vectors and the three Cartesian position-operator matrices; Kwant finalized finite-system import; PythTB 2.x Bloch/finite import; and generic finite-matrix import with optional non-orthogonal overlap matrices.
- Wannier90 WSVEC corrections are element-specific and apply to both Hamiltonian and TB position-operator interpolation. The reader respects `write_ndegen_applied=.true.`, caps each element at eight shifts, caps the total by default at 1,000,000 shifts, and limits WSVEC file size to 256 MiB by default.
- Implemented QALC model-bundle format v2: sparse Hamiltonian and optional overlap persistence, typed checksummed auxiliary arrays, JSON metadata, source validation, strict archive/schema/size checks, and load-time matrix revalidation. The loader remains backward-compatible with bundle format v1. Wannier90 TB bundles preserve lattice vectors in metadata, position matrices/R vectors, and WSVEC shift vectors/counts when used.
- Implemented the installed `qalc` command with `models`, `run`, `serve`, `import`, and `inspect`. Import providers include Wannier90 HR, Wannier90 combined TB, PythTB 2.x, Kwant, and dense NumPy `H`/optional `S` matrices. PythTB and Kwant use trusted user-supplied Python model factories; factory code executes in the user's process and is not sandboxed.
- The unified runner registers **362 tests**. Ten optional upstream checks cover three live Kwant checks, four live PythTB checks and three live Wannier90 checks (silicon bands, LaCoO3/WSVEC bands, and the real Fe combined-TB parser); the dependency-light Python 3.10–3.13 matrix skips those ten. A separate dedicated live job runs the independent WannierBerri 26.11 Fe and Te spectral cross-checks and Fe/Te position-operator cross-checks. The live Wannier90 job also exercises a pinned combined-TB/WSVEC pair against an independently expanded R+T Fourier reference, including the pre-applied-weight mode.
- Two pinned official Wannier90 band-reference comparisons pass: silicon (8 bands, 190 k-points; max absolute band error 1.45211321421e-05 eV) and LaCoO3 with WSVEC (1 band, 371 k-points; max error 2.42905052357e-05 eV; max Hermiticity residual 8.9e-17; max eigenpair residual 2.23e-17). The pinned real Fe `Fe_tb.dat` supplies an additional 18-Wannier-function, 27-R-vector model and is checked against WannierBerri 26.11 on 37 points from its matching `Fe.win` path: the maximum raw band-energy difference is 6.03961325396e-14 eV, the weighted real-space hopping matrices and directly evaluated Bloch matrices match at printed precision, and the maximum raw Hermiticity residual is 7.1607233461e-15 eV. Live Kwant 1.5.0 and PythTB 2.0.2 checks compare against analytic/upstream matrices and spectra. The same Fe file also validates all three position-operator components: real-space matrices match the independent reader exactly at printed precision, raw Bloch matrices agree within 5.55111773712e-16 Angstrom, and Hermitian-projected Bloch matrices agree within 5.55111512313e-16 Angstrom. QALC's default position interpolation now applies that Hermitian projection; `hermitian=False` exposes the raw Fourier sum. QALC also infers the Cartesian Wannier centres from the onsite R=0 block and provides `convention_ii_to_i=True`; the inferred centres match WannierBerri at printed precision and the convention-I Bloch matrices agree within 2.72351585728e-16 Angstrom. The pinned Te combined-TB model adds a second position-operator reference: 24 Wannier functions, 195 R vectors and 37 path points; real-space matrices match at printed precision, raw and Hermitian-projected Bloch matrices agree within 5.3291e-15 Angstrom, inferred centres match at printed precision, and convention-I matrices agree within 2.7756e-15 Angstrom. Its raw convention-II anti-Hermitian residual reaches 0.805682698403 Angstrom, so the raw and projected outputs remain explicitly distinct. The same spinor-enabled Te file's Hamiltonian test compares all 24 bands at 37 points: weighted real-space hopping matrices match at printed precision, Bloch Hamiltonian matrices agree within 9.76998110138e-15 eV, and band energies agree within 1.86517468137e-14 eV. A real Te `.qalc` bundle round trip also preserves the 24-dimensional Hamiltonian, lattice metadata, all 195 R vectors and the full `(195, 3, 24, 24)` position array (5,391,360 uncompressed bytes); the complete archive is 5,101,877 bytes.
- The Wannier90 TB parser is exercised with synthetic writer-layout fixtures and the pinned upstream Fe and Te real-material seedname_tb.dat files, including lattice vectors, Hamiltonian blocks, position blocks, R-order validation, optional WSVEC corrections, CLI bundle round trips and the runnable Python quickstart. A separate pinned external combined-TB/WSVEC fixture checks all three position components under pair-specific R+T expansion and verifies that write_ndegen_applied=true is not applied twice. This WSVEC fixture is a file-format/interpolation check with no established material identity; it is not a material-accuracy benchmark. The Fe/Te spectral and Fe/Te position checks are independent-reader interoperability regressions on shared Wannier models, not independent DFT or experimental accuracy benchmarks. WannierBerri's default Energy tabulator groups near-degenerate bands within its 1e-4 eV threshold; QALC's comparison explicitly sets that threshold to zero to compare individual eigenvalues, while the default group-average shift is reported separately.
- Pinned combined-TB/WSVEC interpolation results: at 7 generic k-points, the QALC folded-grid Hamiltonian agrees with an independent R+T real-space Fourier sum within 8.88224096745e-16 eV; raw position matrices agree within 9.11891567444e-16 Angstrom; and Hermitian-projected position matrices agree within 8.881784197e-16 Angstrom. The raw position sum's anti-Hermitian residual reaches 0.108946281 Angstrom. A derived write_ndegen_applied=true expanded-output test confirms no double application: at 4 k-points, H agrees within 8.8906901101e-16 eV and raw positions within 8.881784197e-16 Angstrom. The source TB+WSVEC bundle round trip also passes.
- Matrix NPZ imports preflight ZIP members and expanded size (256 MiB default). The WSVEC parser checks file bytes and shift budgets before allocating translation groups. Runnable PythTB, Kwant, NumPy H/S, Wannier90 HR/WSVEC and Wannier90 TB examples are included.
- Source and wheel packaging pass a dedicated CI job. The source archive contains 326 entries and the wheel 45; CI installs both in isolated environments and executes the installed command and module imports outside the source tree.
- All nine jobs passed in [GitHub Actions run 47858334039](https://github.com/AgentZarif/QALC/actions/runs/47858334039), including the real combined-TB/WSVEC interpolation, the expanded-output no-double-application check, and WSVEC bundle round trip. Python 3.13 reports 362 tests, OK (skipped=10); the package job verified 326 source-distribution entries and 45 wheel entries.
- Remaining release blockers: broader spectral coverage across additional materials/providers; additional import formats; full source hopping/lead/finite-cut serialization; and cross-platform packaging validation. The Fe/Te spectral comparisons establish agreement between independent readers of the same Wannier models, not independent physical accuracy. Provider-specific overlap import should be added only for formats that genuinely supply non-orthogonal-basis S; the standard Wannier90 HR output is already in the orthonormal Wannier basis.

### Work packages

**2.0-A — Interchange and metadata contract**

- Define an explicit model-import result carrying the Hamiltonian, source/provider, basis ordering, parameter values, units and validation report.
- Do not infer units, boundary conditions, lattice vectors, orbital centres, spin order or particle-hole conventions when the source does not provide them.
- Preserve overlap matrices when the external provider supplies a generalized problem H c = E S c.
- Keep imports deterministic and dependency-light; optional upstream packages must not become mandatory QALC dependencies.

**2.0-B — First external adapters**

- Wannier90 seedname_hr.dat: parse Wigner-Seitz degeneracies and the complete set of H_mn(R) matrix elements; evaluate H(k) in reduced reciprocal coordinates using the documented Fourier convention; allow QALC validation/eigensolvers on a selected k-point matrix.
- Kwant finalized finite systems: import the system Hamiltonian through its sparse matrix interface and retain the site-order orbital multiplicities and parameter values.
- PythTB 2.x periodic and finite matrix imports are now implemented, with numeric source snapshots and periodic reconstruction. Follow-up candidates include additional Wannier/DFT-export formats and broader provider-specific reference coverage; these are candidates, not promised adapters.

**2.0-C — User workflow**

- The versioned portable `.qalc` model-bundle format is implemented. It stores the assembled sparse Hamiltonian, optional overlap matrix, metadata, source validation record and checksums; see docs/MODEL_BUNDLE.md.
- The installed `qalc` CLI exposes `import`, `inspect`, `export` and `evaluate` alongside the existing simulation commands. Import supports Wannier90, PythTB, Kwant, dense NumPy H/S, SciPy sparse CSR/CSC NPZ and Matrix Market coordinate H/S. Export supports dense NPZ, sparse NPZ and Matrix Market while guarding overlap loss and dense allocations. Evaluate solves stored matrices or reconstructs supported Wannier90/PythTB source snapshots at new k-points.
- Import summaries report provider, dimension, overlap presence and validation; inspect reports matrix sparsity, Hermiticity residual, source metadata and explicit omissions.
- CLI regression tests cover matrix H/S and Wannier90 imports, factory loading, bundle inspection and failure handling. Dedicated live tests exercise PythTB and Kwant factory imports against real upstream packages; CI smoke-tests the installed command and its help interfaces.

**2.0-D — Validation and reproducibility**

- Unit tests for malformed/incomplete external files, duplicate records, inconsistent bases and non-finite values.
- Compare imported Bloch Hamiltonians against small hand-computed fixtures and upstream reference calculations.
- Preserve energy/Fourier conventions and degeneracy factors exactly.
- Test on every supported Python version in CI.
- Keep unsupported observables explicitly undefined instead of guessing from matrix shape.

### 2.0.0 release gate

QALC 2.0.0 is not ready merely because an adapter can read a file. It should ship only when:

1. At least two real external workflows are supported and documented (the first targets are Wannier90 and Kwant).
2. Basis order, units, source parameters and missing metadata are explicit in import results.
3. Import validation catches malformed files and invalid matrices without silent repair.
4. Independent reference fixtures reproduce the same matrices and selected spectra within stated tolerances.
5. Existing QALC 1.0.0 regression behavior remains intact.
6. The Python API and user documentation make the supported and unsupported physics boundaries clear.

## Engineering sequence

1. Complete and review the initial interoperability primitives and Wannier90 importer. **Done.**
2. Add the Kwant adapter and test against a real small finalized system while retaining dependency-light mock tests. **Done.**
3. Implement and test the portable QALC model bundle, including optional overlap storage, integrity checks and provenance. **Done for the current schema and supported metadata.**
4. Add a second Bloch-model adapter (PythTB) after verifying spin and Fourier conventions. **Done for PythTB 2.x periodic and finite matrix imports.**
5. Add CLI import/inspect/export/evaluate commands after the Python API and bundle format stabilize. **Implemented; real PythTB/Kwant factories, dense/sparse/Matrix Market interchange, generalized H/S round trips and new-k Wannier90/PythTB evaluation are covered by tests.**
6. Prepare the 2.0.0 release audit, packaging checks and compatibility matrix. **Engineering gates met for documented scope; versioned candidate CI and tag remain pending.**

## Non-goals for 2.0.0

- Do not rename the existing codebase or claim it has become an ab-initio solver.
- Do not implement DFT or Hartree–Fock from scratch.
- Do not infer a topological invariant for an arbitrary imported matrix.
- Do not label a model topological solely because an eigenvalue gap appears open at one finite size or one k-point.
- Do not use AI-generated interpretations as evidence; every report must be traceable to equations, source data and numerical checks.

## Why these adapters

The QALC 0.8 Hamiltonian-core documentation already identifies the missing bridge: model builders, basis metadata, geometry adapters, units and domain-specific observables were outside the original matrix-only layer, and external Wannier/DFT adapters were not yet implemented. The 2.0 objective closes that gap without pretending to replace the upstream electronic-structure or transport tools.
