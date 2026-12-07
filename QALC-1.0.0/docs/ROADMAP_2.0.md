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

### Current implementation status — 2026-12-07

- Implemented the external-model layer: strict Wannier90 `seedname_hr.dat` parsing and reduced-coordinate Bloch evaluation; Kwant finalized finite-system import; PythTB 2.x Bloch/finite import with PythTB unit-cell geometry and spin descriptors retained; and a generic finite-matrix importer with optional non-orthogonal overlap matrices.
- Implemented the versioned portable `.qalc` bundle: sparse Hamiltonian and optional overlap persistence, source metadata, source validation record, SHA-256 integrity checks, strict archive/schema/size checks, and load-time matrix revalidation.
- Implemented the installed `qalc` command with `models`, `run`, `serve`, `import`, and `inspect`. Import providers are Wannier90, PythTB 2.x, Kwant, and dense NumPy `H`/optional `S` matrices. PythTB and Kwant CLI imports use an explicitly trusted user-supplied Python model factory; factory code executes in the user's Python process and is not sandboxed.
- The unified runner now registers **337 tests**. Eight optional live methods/classes cover three real-Kwant paths, four real-PythTB paths and one real-Wannier90 reference check. The dependency-light Python 3.10–3.13 matrix skips those eight when their optional dependencies/reference files are absent; dedicated jobs execute them.
- Wannier90 interoperability now supports optional `seedname_wsvec.dat` translations for `use_ws_distance=.true.`, with per-`(R,m,n)` phase averages and double-application avoidance for `write_ndegen_applied=.true.`. A second pinned official dataset (LaCoO3: 1 band, 371 k-points) reproduces the band path with max absolute error 2.42905052357e-05 eV; the silicon reference remains at max error 1.45211321421e-05 eV. The live-Wannier90 job passed in [GitHub Actions run 47775694492](https://github.com/AgentZarif/QALC/actions/runs/47775694492).
- The pinned official Wannier90 silicon validation compares all 8 bands at 190 k-points for an 8-Wannier / 93-R-vector Hamiltonian. Maximum absolute energy error is 1.45211321421e-05 eV; maximum Hermiticity residual is 2.65e-16; maximum eigenpair residual is 4.23e-14.
- The dedicated live jobs validate Kwant 1.5.0 finite systems, PythTB 2.0.2 periodic/finite models and the pinned Wannier90 tutorial reference. The live PythTB and Kwant jobs now also exercise the installed CLI factory-import path end-to-end. The Python matrix smoke-tests the installed `qalc` entry point and its `import`/`inspect` help commands. Matrix `.npz` imports also preflight the ZIP member list and expanded size before NumPy reads arrays; the default limit is 256 MiB, and duplicate/unexpected members are rejected. Runnable CLI factory examples for PythTB and Kwant, plus a dense H/S NPZ quickstart, are included in `examples/` and exercised by live or CLI regression tests. All seven jobs passed in GitHub Actions run [47771231890](https://github.com/AgentZarif/QALC/actions/runs/47771231890); the Python 3.13 log reports 337 tests, OK (skipped=8).
- Source and wheel packaging now pass a dedicated CI job: the sdist includes the CLI, integration modules, docs, tests and runnable examples; the wheel installs into an isolated environment and its `qalc` command and runtime imports pass. The preliminary release audit is recorded in `docs/RELEASE_AUDIT_2.0.0.md`; the package remains 1.0.0 and this is not release approval. All eight jobs passed in GitHub Actions run [47772331447](https://github.com/AgentZarif/QALC/actions/runs/47772331447); the package job installs from both the wheel and the source archive.

- Remaining release blockers: broader real-material reference coverage beyond the silicon tutorial; additional formats; full source hopping/lead/finite-cut serialization; and cross-platform packaging validation. Add provider-specific overlap import only for upstream formats that genuinely expose a non-orthogonal-basis S matrix. The standard Wannier90 HR output is in the orthonormal Wannier basis; its .mmn Bloch-neighbor overlaps and .r.dat position matrix elements are not generalized-eigenproblem S. Unit/live regression assertions for this contract pass in [run 47773260966](https://github.com/AgentZarif/QALC/actions/runs/47773260966).

### Work packages

**2.0-A — Interchange and metadata contract**

- Define an explicit model-import result carrying the Hamiltonian, source/provider, basis ordering, parameter values, units and validation report.
- Do not infer units, boundary conditions, lattice vectors, orbital centres, spin order or particle-hole conventions when the source does not provide them.
- Preserve overlap matrices when the external provider supplies a generalized problem H c = E S c.
- Keep imports deterministic and dependency-light; optional upstream packages must not become mandatory QALC dependencies.

**2.0-B — First external adapters**

- Wannier90 seedname_hr.dat: parse Wigner-Seitz degeneracies and the complete set of H_mn(R) matrix elements; evaluate H(k) in reduced reciprocal coordinates using the documented Fourier convention; allow QALC validation/eigensolvers on a selected k-point matrix.
- Kwant finalized finite systems: import the system Hamiltonian through its sparse matrix interface and retain the site-order orbital multiplicities and parameter values.
- Follow-up candidates after these contracts are tested: PythTB Bloch Hamiltonians and additional Wannier/DFT-export formats. These are candidates, not guaranteed supported adapters.

**2.0-C — User workflow**

- The versioned portable `.qalc` model-bundle format is implemented. It stores the assembled sparse Hamiltonian, optional overlap matrix, metadata, source validation record and checksums; see docs/MODEL_BUNDLE.md.
- The installed `qalc` CLI exposes `import` and `inspect` in addition to the existing simulation commands. Import supports Wannier90, PythTB, Kwant and dense NumPy H/S inputs; inspect reloads, checks the bundle schema and hashes, reconstructs matrices and reruns validation.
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
