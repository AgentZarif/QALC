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

- Implemented in this development branch: a strict Wannier90 hr.dat parser, reduced-coordinate Bloch Hamiltonian evaluation, QALC wrapping with Hermiticity checks, Kwant and PythTB 2.x adapters, and a generic finite-matrix importer supporting optional non-orthogonal overlap matrices.
- Added 33 core integration and model-bundle tests, two optional real-Kwant tests, three optional real-PythTB tests and one optional end-to-end real-Wannier90 reference test. The unified runner registers 322 tests; the dependency-light Python 3.10–3.13 matrix skips the six upstream-specific test methods, while dedicated jobs run all six.
- The dedicated CI workflow tests pinned official Wannier90 silicon output: 8 Wannier functions, 93 R-vectors, 190 k-points, and all 8 interpolated bands compared to the tutorial's reference. Maximum absolute energy error is 1.45211321421e-05 eV; maximum Hermiticity residual is 2.65e-16; maximum eigenpair residual is 4.23e-14. It also constructs actual periodic and finite PythTB 2.x models, tests scalar parameter evaluation and compares imported matrices/spectra against the upstream API; the live Kwant job tests real finite one- and two-orbital systems. All core and live-integration jobs passed in GitHub Actions run 47759223513.
- Implemented a versioned portable .qalc bundle with sparse matrix/optional overlap persistence, SHA-256 integrity checks, strict archive/schema/size checks, and load-time Hermiticity revalidation.
- Still outstanding: broader real-material reference coverage beyond the silicon tutorial example, provider-level overlap-matrix import for specific adapters, additional import formats, and stable CLI import/inspection commands.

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

- The first portable .qalc model-bundle format is implemented. It stores the assembled sparse Hamiltonian, optional overlap matrix, metadata, source validation record and checksums; see docs/MODEL_BUNDLE.md.
- Expose stable Python functions first; only then expose mature import paths through the CLI.
- Provide import summaries that show dimension, matrix sparsity, Hermiticity residual, source metadata and explicit omissions.
- Save an auditable portable QALC model bundle after the metadata contract is stable.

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

1. Complete and review the initial interoperability primitives and Wannier90 importer.
2. Add the Kwant adapter and test against a real small finalized system when the optional package is available; retain mock-based tests for the dependency-light core.
3. Extend and review the portable QALC model bundle so units, basis ordering, geometry, boundary conditions, overlap and provenance are retained whenever supplied by an adapter.
4. Add a second Bloch-model adapter (PythTB is the current candidate) after verifying its spin and Fourier conventions.
5. Add CLI import/inspect commands only when the Python API and bundle format are stable.
6. Prepare the 2.0.0 release audit and compatibility matrix.

## Non-goals for 2.0.0

- Do not rename the existing codebase or claim it has become an ab-initio solver.
- Do not implement DFT or Hartree–Fock from scratch.
- Do not infer a topological invariant for an arbitrary imported matrix.
- Do not label a model topological solely because an eigenvalue gap appears open at one finite size or one k-point.
- Do not use AI-generated interpretations as evidence; every report must be traceable to equations, source data and numerical checks.

## Why these adapters

The QALC 0.8 Hamiltonian-core documentation already identifies the missing bridge: model builders, basis metadata, geometry adapters, units and domain-specific observables were outside the original matrix-only layer, and external Wannier/DFT adapters were not yet implemented. The 2.0 objective closes that gap without pretending to replace the upstream electronic-structure or transport tools.
