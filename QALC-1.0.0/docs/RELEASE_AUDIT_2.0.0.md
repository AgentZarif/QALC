# QALC 2.0.0 — preliminary release audit

**Audit date:** 2026-12-07  
**Audit status:** Development checkpoint; not release approval  
**Package version:** 1.0.0 (unchanged)  
**Target:** 2.0.0 external-model interoperability

This document records the present evidence for the QALC 2.0.0 engineering gates. A passing CI run does not by itself approve a release. The package remains version 1.0.0 until the remaining scientific, interoperability and distribution questions are closed and a final release decision is made.

## Executive result

The core 2.0 interoperability workflow, CLI, portable model bundle, source-distribution manifest, wheel build and isolated wheel installation have all been implemented and exercised in GitHub Actions. Eight jobs passed in [run 47772331447](https://github.com/AgentZarif/QALC/actions/runs/47772331447): the Python 3.10–3.13 regression matrix, live Kwant 1.5.0, live PythTB 2.0.2, pinned Wannier90 silicon validation, and a source/wheel packaging job.

The Python 3.13 regression log reports **337 tests passed, 8 skipped**. Those eight optional upstream-specific tests are executed by dedicated CI jobs. The package-build job built one sdist and one wheel, checked their contents, installed the wheel in an isolated virtual environment, and smoke-tested the installed `qalc` executable outside the source tree.

## Additional Wannier90 validation: Wigner-Seitz vector mapping

The pinned LaCoO3 tutorial has `use_ws_distance=.true.` and supplies `lco_wsvec.dat` alongside its HR and 371-point band path. QALC now reads the per-`(R,m,n)` translations and evaluates each matrix element using the phase average over `R+T`, divided by both the HR degeneracy and the shift multiplicity. It recognizes `write_ndegen_applied=.true.` and skips reapplication. The real upstream reference passed with max absolute band error 2.42905052357e-05 eV, Hermiticity residual 8.9e-17, eigenpair residual 2.23e-17 and max imaginary part 5.53e-16. The same job continued to pass the silicon reference (max band error 1.45211321421e-05 eV). The live Wannier90 job is green in [run 47775694492](https://github.com/AgentZarif/QALC/actions/runs/47775694492).

## Release-gate assessment

| Gate | Current assessment | Evidence and remaining boundary |
|---|---|---|
| At least two documented real external workflows | **Passed for current scope** | Real finite-system imports with Kwant; periodic/finite model imports with PythTB; pinned Wannier90 silicon band-reference workflow. |
| Explicit basis, units, parameters and missing metadata | **Passed with stated limitations** | Adapters record source basis ordering, units where defined, parameters and explicit omissions. QALC does not invent source metadata. PythTB unit-cell lattice/orbital descriptors are retained; full hopping and finite-cut serialization is not. |
| Reject malformed or invalid imports without silent repair | **Passed for implemented paths** | Wannier90 parser guards, Hermiticity checks, generalized H/S validation, bundle schema/hash/size checks, and NPZ ZIP-member/expanded-size preflight are tested. |
| Independent matrix/spectrum reference checks | **Passed for current fixtures** | Wannier90 silicon: all 8 bands at 190 k-points; maximum absolute energy error 1.45211321421e-05 eV, maximum Hermiticity residual 2.65e-16, maximum eigenpair residual 4.23e-14. Live PythTB matrices are compared with the upstream API; Kwant finite matrices/spectra are compared with analytic references. |
| Preserve QALC 1.0 regression behavior | **Passed in current CI matrix** | Unified runner reports 337 tests. Python 3.10, 3.11, 3.12 and 3.13 jobs all passed. Eight optional live tests are run separately. |
| Python API and user documentation state physics boundaries | **Passed for current documented features** | CLI, external integration, bundle and roadmap docs distinguish matrix import from reconstruction of source models or automatic topology computation. QALC is not represented as a DFT/Hartree–Fock package. |
| Build source and wheel distributions | **Passed** | CI built one `qalc_research_prototype-1.0.0.tar.gz` and one `qalc_research_prototype-1.0.0-py3-none-any.whl`. |
| Verify packaged file contents | **Passed for checked files** | The sdist contained 324 entries, including the CLI, integration modules, tests, documentation and runnable examples. The wheel contained 45 entries, including the CLI and runtime integration/bundle modules. |
| Install and execute the built wheel | **Passed on CI Python 3.12 / Ubuntu** | Wheel was installed into a fresh virtual environment. The installed `qalc --version`, `--help`, `models --json`, `import --help` and `inspect --help` commands ran outside the source tree; installed module imports passed. |
| Install and execute from the built sdist | **Passed on CI Python 3.12 / Ubuntu** | The sdist was installed with pip into the same isolated environment, which built and installed the package from source. The installed `qalc` version, model list, import/inspect help and runtime module imports passed outside the source tree. |

## Implemented software surface

### External Hamiltonian import

- **Wannier90:** strict `seedname_hr.dat` parsing, Wigner–Seitz degeneracy handling, reduced-coordinate Bloch evaluation, and Hermiticity validation.
- **Kwant:** finalized finite-system sparse-matrix import, retaining site-order orbital multiplicities and caller parameters.
- **PythTB 2.x:** one periodic Bloch matrix or a finite zero-dimensional matrix per call; public unit-cell geometry and spin descriptors are copied into JSON provenance where exposed by the model.
- **Generic matrix:** dense `H` with optional overlap `S), retaining the generalized eigenproblem `H c = E S c` when supplied.

PythTB and Kwant remain optional upstream dependencies. Their CLI routes use a user-provided Python model factory. Factory code runs in the user's Python process and is not sandboxed; the CLI documentation warns users to load only trusted source files.

### Portable model bundles

The `.qalc` ZIP format stores a sparse CSR Hamiltonian, optional overlap matrix, JSON metadata, source validation record and SHA-256 checksums. Load-time checks reject unexpected/duplicate members, unsupported schema versions, oversized archives, checksum mismatches, shape mismatches and invalid Hermitian matrices.

### Command line

The installed `qalc` command exposes `models`, `run`, `serve`, `import` and `inspect). The importer supports one selected Wannier90 Bloch matrix, one PythTB matrix, one finalized Kwant matrix, or a dense NumPy `.npz` containing `H` and optional `S`. Generic NPZ inputs are preflighted before NumPy loads the arrays: only `H.npy` and optional `S.npy` are accepted, duplicate/unexpected members are rejected, and expanded size is limited to 256 MiB by default.

## Wannier90 overlap interpretation

The official Wannier90 methodology forms Wannier functions from Bloch states using a unitary `U(k)` transformation. The standard `seedname_hr.dat` therefore supplies Hamiltonian matrix elements in the Wannier-function basis; the QALC importer treats it as an ordinary Hermitian eigenproblem and does not attach a separate overlap matrix. The documented `seedname.mmn` contains overlaps between cell-periodic Bloch states at neighboring k-points for the Wannierization procedure, while `seedname.r.dat` contains position-operator matrix elements. Neither is a generalized-eigenproblem `S(k)` matrix, and the official file-format reference does not document a `seedname_sr.dat` output. See [Wannier90 methodology](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/methodology/), [files](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/files/) and [post-processing](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/postproc/). The unit-level and live silicon-reference tests also assert that the imported HR Hamiltonian carries no separate overlap matrix; all eight jobs passed in [run 47773260966](https://github.com/AgentZarif/QALC/actions/runs/47773260966), with 337 Python 3.13 tests (8 optional skips) and the reference residuals unchanged.

## Remaining release blockers and limitations

1. **Broader external reference coverage.** The pinned silicon Wannier90 tutorial is a real upstream reference, but it is only one material/system. Additional independently sourced material references are needed before treating Wannier90 support as broadly validated.
2. **Provider-specific overlap imports, only where applicable.** The standard Wannier90 `seedname_hr.dat` is in the orthonormal Wannier-function basis and does not require a separate generalized-eigenproblem `S` matrix. Wannier90's `.mmn` contains neighboring-k Bloch overlaps used for Wannierization, and `.r.dat` contains position-operator elements; neither is `S`. The current Kwant/PythTB tight-binding adapters likewise do not expose a separate non-orthogonal `S` through their present contracts. The generic QALC H/S importer and bundle already support a genuine overlap matrix when an upstream provider supplies one in the same basis. Future provider-specific overlap support should be added only for a verified non-orthogonal source format/API.
3. **Source-model reconstruction.** A bundle preserves the imported matrix and metadata, not the full source object. PythTB hopping terms, Kwant leads and lead modes, finite cuts, full geometry and source-specific boundary-condition structures are not comprehensively serialized.
4. **Platform coverage.** The current hosted matrix and packaging smoke test run on Ubuntu. Windows and macOS installation/build compatibility has not been established by this workflow.
5. **Release engineering review.** A final compatibility audit, version/metadata review, release notes, source/wheel provenance and explicit approval remain necessary.

## Distribution notes

- The wheel currently contains the importable runtime modules and console entry point. The sdist additionally carries the documentation, tests and runnable examples specified by `MANIFEST.in`; the example factory files are not promised as installed wheel data files.
- The distribution built in CI is still version **1.0.0**. No 2.0.0 version bump, tag or release has been made.
- The `.qalc` bundle format is currently version 1. Its schema is independent of the Python package version.

## Reproduction

From `QALC-1.0.0`:

```bash
python -m pip install --upgrade build
python -m build --sdist --wheel
python test_qalc.py
```

The hosted CI record is [QALC 2.0 interoperability run 47771840032](https://github.com/AgentZarif/QALC/actions/runs/47771840032). See [TESTED_ENVIRONMENT.md](../TESTED_ENVIRONMENT.md), [ROADMAP_2.0.md](ROADMAP_2.0.md), [EXTERNAL_INTEGRATIONS.md](EXTERNAL_INTEGRATIONS.md), [MODEL_BUNDLE.md](MODEL_BUNDLE.md) and [CLI.md](CLI.md) for protocols and user-facing limitations.
