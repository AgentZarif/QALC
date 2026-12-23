# Changelog

## 3.0.0 development — safety and scientific-validation hardening (unreleased)

- Unify native execution-state interpretation across multi-engine experiments and dependency-aware DAG workflows; halted native reports remain failed and are preserved with result hashes.
- Add strict Superatom study admission controls for calculation count, scan grids, finite-difference work, stability/contour sweeps, angular momentum, and aggregate estimated work.
- Share Furqan's process-wide run slot across direct calls and workflow execution: direct calls fail fast when busy, while managed workflow tasks wait for the same slot.
- Add a provenance-checked `furqan.pde-run-diagnostics` artifact for scalar field summaries, verifier diagnostics and stability logs; do not imply access to full spatial fields or PDE certification.
- Enforce Superatom optional-dependency upper bounds as well as minimum versions.
- Add cooperative cross-process locking for project workspace writers and artifact-store writers/verification; add process-level concurrency regression tests.
- Reject non-loopback binds through the unauthenticated qalc serve development CLI.
- Strengthen project task-record/provenance validation, artifact JSON validation, and validation-report status consistency.
- Make Hamiltonian Hermiticity and generalized-eigenpair residuals scale-invariant, and reject QALC Core bool/string numeric coercion at the engine boundary.
- Keep QALC 3.0.0 unreleased until all CI, numerical, packaging, security-boundary, and independent-review gates pass.
- Publish measurable 3.0.0 source, portability, engine-specific numerical, artifact/provenance, deployment, and independent-review exit criteria.

## 3.0.0 development — unified QALC Core, Furqan, and Superatom engines (unreleased)

- Add Furqan's Fourier pseudo-spectral Navier–Stokes and Gray–Scott PDE solvers as a vendored first-party engine in the QALC monorepo.
- Add a strict engine adapter with normalized configuration fingerprints, native report preservation, finite-value/type checks, grid and cell-step limits, and explicit scientific caveats.
- Register Furqan in the engine catalog, common engine runner, local API, and CLI.
- Extend the experiment schema, example manifest, and integration tests to exercise all three engines in one bounded experiment.
- Preserve the upstream Furqan standalone repository and Superatom provenance; no source histories or existing branches are deleted.
- Keep the QALC package metadata at 2.0.0 while 3.0.0 acceptance and release gates remain open.

## 3.0.0 development — workflow persistence in local research projects (unreleased)

- Extend the local `ProjectWorkspace` API with `add_workflow_result` and `list_workflows`.
- Preserve full `qalc.workflow-run-result` documents under `workflows/<workflow-id>/result.json` and store all producer/analysis output artifacts in the shared content-addressed store.
- Verify workflow input-manifest fingerprints, task IDs/order/kinds, engine-result hashes, output artifact digests, dependency graphs and exact producer-to-consumer artifact references.
- Add `qalc project run-workflow`, `add-workflow` and `list-workflows` CLI commands.
- Extend the project manifest with an optional workflow index while retaining compatibility with older v1 manifests and the original directory layout.
- Add end-to-end project persistence, lineage tampering, legacy compatibility and CLI regressions; extend installed-wheel smoke coverage.

## 3.0.0 development — dependency-aware typed-artifact research workflow DAG (unreleased)

- Add a separate `qalc.workflow` v1 DAG manifest and `qalc.workflow-run-result` v1 result contract; the existing independent-task `qalc.experiment` v1 contract is unchanged.
- Validate task IDs, unknown/duplicate dependencies, supported typed inputs and dependency cycles before scheduling.
- Execute independent ready nodes concurrently within a bounded worker pool while preserving manifest order in results.
- Add a typed artifact reference from a QALC Core periodic-chain producer task to a dependent `diagonalize_hermitian` analysis node.
- Record producer task ID, artifact ID/type and SHA-256 in the consumer report; generate spectrum/eigensystem artifacts with numerical residual evidence.
- Skip downstream tasks when prerequisites fail, and reflect artifact extraction skips/errors in workflow status.
- Expose the DAG runner through Python, CLI and the local API; publish schemas, a runnable workflow example and DAG regression tests.
- Keep the initial DAG deliberately narrow: no generalized eigenproblems, implicit unit conversions, cross-engine physical coupling, chained analysis nodes, checkpoint/resume or distributed scheduler.

## 3.0.0 development — dependency-aware typed-artifact research workflows (unreleased)

- Add a separate `qalc.workflow` v1 DAG manifest and `qalc.workflow-run-result` v1 report, without changing independent-task `qalc.experiment` v1 semantics.
- Validate task IDs, dependency references, duplicate dependencies and cycles before execution.
- Schedule independent ready nodes concurrently within bounded worker limits and preserve manifest order in results.
- Add typed artifact references from producer tasks to dependent analysis tasks, including producer task ID and content SHA-256.
- Add the first analysis node, `diagonalize_hermitian`, which consumes a validated, explicitly orthonormal QALC Core periodic-chain Hamiltonian and produces spectrum/eigenpair artifacts with numerical residual checks.
- Preserve partial failures and mark downstream tasks skipped when dependencies fail; reflect artifact extraction skips/errors in the overall workflow status.
- Expose the workflow through Python, CLI and local API; add formal input/result schemas, a runnable example and DAG regressions.

## 3.0.0 development — QALC Core scientific-output pipeline (unreleased)

- Add the `qalc.wavefunction-state` type for periodic-chain final wavefunctions, retaining exact complex amplitudes, time, norm, energy moments, basis ordering and source hashes.
- Add a periodic-chain Hamiltonian reconstruction from the normalized QALC Core input after verifying its SHA-256 against the engine-run provenance.
- Add ordinary Hermitian diagonalization to typed spectrum/eigensystem artifacts, including eigenpair and orthogonality residuals.
- Require explicit orthonormal-basis metadata; reject overlap matrices/generalized eigenproblems and unsupported QALC Core geometry mappings.
- Extend experiment ingestion, API/CLI, schemas, tests and installed-wheel smoke checks.

## 3.0.0 development — QALC Core scientific-output pipeline (unreleased)

- Add a typed `qalc.wavefunction-state` artifact for the completed QALC Core periodic-chain final state, preserving complex amplitudes, time, norm, energy expectation/variance, site ordering and source hashes.
- Add deterministic periodic-chain Hamiltonian reconstruction from the SHA-256-verified normalized QALC Core input, explicitly documenting that the matrix is reconstructed by the existing model builder rather than copied from the native report.
- Add a scoped `numpy.linalg.eigh` analysis operation that emits typed spectrum/eigensystem artifacts and records eigenpair and orthogonality residuals.
- Reject overlap matrices, generalized eigenproblems and unsupported model basis mappings instead of silently treating them as ordinary orthonormal Hermitian matrices.
- Extend CLI, local API, experiment ingestion, artifact-store schema, end-to-end tests and installed-wheel smoke coverage for this workflow.

## 3.0.0 development — portable local research-project workspace (unreleased)

- Expose the local `ProjectWorkspace` API and versioned `qalc.research-project` v1 manifest.
- Add `qalc project init/run/add-experiment/list/verify` to run experiments into a project, preserve original result records and ingestion reports, and reference content-addressed artifacts.
- Verify project result/report hashes, ingestion provenance links, artifact references, object-store integrity and unindexed files.
- Add a formal project-manifest JSON Schema and end-to-end tests for the Python and CLI workflows, including corruption and path-safety checks.
- At this project-workspace development checkpoint, storage was still single-writer without interprocess coordination; later QALC 3.0 hardening added cooperative local OS-level file locks. Hosted collaboration and remote synchronization remain future work.

## 3.0.0 development — explicit experiment artifact ingestion (unreleased)

- Add `ingest_experiment_artifacts` to verify a completed multi-engine experiment result and deposit supported typed artifacts into a local store.
- Verify the preserved experiment input-manifest hash, task order, each successful engine-result hash, and engine identity before extraction.
- Extract QALC Core scoped validation reports and completed Superatom radial eigensystems; record unsupported operations, failed source tasks and per-task extraction/storage errors.
- Add the `qalc experiment ingest-artifacts` CLI command and a versioned ingestion-report JSON Schema.
- Preserve the original experiment result, keep physics engines independent, and deduplicate repeat ingestion using content-addressed artifact hashes.

## 3.0.0 development — local content-addressed artifact store (unreleased)

- Add a local content-addressed store for validated `qalc.scientific-artifact` records, keyed by canonical SHA-256.
- Add a versioned `qalc.artifact-store` manifest and object layout under `objects/<sha256>.json`.
- Add Python `ArtifactStore.put/get/list/verify` operations, deduplication, atomic file replacement, retrieval-time hash and manifest-metadata checks, and orphan/corruption reporting.
- Expose `qalc artifact put/get/list/verify` commands and publish the store manifest JSON Schema.
- At this artifact-store development checkpoint, v1 did not yet have multi-process locking; later QALC 3.0 hardening added cooperative local OS-level file locks. Remote synchronization, permissions, backups and binary sidecars remain future work.

## 3.0.0 development — scoped QALC Core validation artifacts (unreleased)

- Add explicit extraction from a completed QALC Core engine result into a typed `qalc.validation-report`.
- Verify the preserved normalized input configuration against the source SHA-256 before extraction.
- Record requested propagation completion, distinguish sentinel non-halt from symbolic-law verification, and preserve maximum symbolic residuals plus configured sentinel tolerances.
- Scope a passed status strictly to the configured QALC Core execution/sentinel gates; do not present it as physical validation, convergence or experimental agreement.
- Expose the extractor through Python, CLI and the local API, with synthetic and real-engine regressions.

## 3.0.0 development — explicit native Superatom artifact extraction (unreleased)

- Add a narrow extractor for one completed `superatom-ti` `fd_eigensystem` calculation, producing a typed `superatom.radial-eigensystem` artifact.
- Preserve radial-grid values, energies, spinor components, basis ordering, discrete normalization, grid boundary label, model/sector metadata and source configuration/result hashes.
- Reject incompatible engine/native schemas, other calculation types, missing states and incomplete provenance; retain the complete native engine report unchanged.
- Test both a structural fixture and an actual Superatom solver run when optional engine dependencies are installed.
- This does not convert radial states into a Hamiltonian or generic eigensystem; QALC Core extraction and cross-engine converters remain future work.

## 3.0.0 development — typed scientific artifact contracts (unreleased)

- Add the `qalc.scientific-artifact` v1 envelope, Python creation/validation API and stable SHA-256 fingerprint.
- Define initial artifact families for Hamiltonian matrices (including explicit complex values), discrete eigensystems, spectra, observable series, Superatom radial eigensystems and validation reports.
- Enforce scientific-context requirements for units, basis ordering, normalization and boundary conditions where applicable; validate matrix shape and declared Hermiticity, eigenvector dimensions, radial-grid monotonicity and radial-state dimensions.
- Publish the Draft 2020-12 artifact schema and researcher-facing contract guide; include the module and schema in source/wheel distribution checks.
- This is a typed-record and validation foundation only. Automatic engine-report extraction, artifact converters, binary sidecars and DAG-based artifact exchange remain future work.

## 3.0.0 development — reproducible multi-engine experiments (unreleased)

- Add the versioned `qalc.experiment` schema, bounded concurrent runner and Cartesian JSON-Pointer parameter sweeps for independent QALC Core and Superatom tasks.
- Add `qalc experiment run` and `POST /experiments/run` so both specialist engines can run inside one experiment manifest.
- Preserve manifest task order, native engine result envelopes, per-task status/timing, sweep coordinates, per-task configuration hashes, partial failures, the complete input manifest, runtime metadata, input SHA-256 and result SHA-256.
- Add a joint-engine example manifest and concurrency, partial-failure, CLI and API regressions.
- Document the broader research-platform roadmap, typed scientific artifact layer, dependency-aware workflows and long-term researcher workspace.
- Experiment schema v1 does not imply physical coupling or task-to-task dependencies; durable scheduling, checkpoint/resume and cross-engine artifact exchange remain future milestones.

## 3.0.0 development — unified QALC and Superatom engines (unreleased)

- Add a multi-engine registry for QALC Core and the maintained Superatom TI Toolkit.
- Vendor Superatom TI Toolkit 0.14.0 from a pinned upstream commit under `qalc_engines.superatom_ti`, preserving its MIT license and upstream provenance while excluding historical research archives.
- Add a QALC adapter that executes Superatom's public workflow API and wraps the complete native `superatom.run-results` report in a versioned `qalc.engine-run-result` envelope.
- Expose engine catalog, metadata and execution through the local FastAPI service (`GET /engines`, `GET /engines/{engine_id}`, `POST /engines/{engine_id}/run`), alongside the unified CLI.
- Add `qalc engines`, `qalc engine info`, and `qalc engine run` commands; dispatch both QALC Core simulation requests and Superatom researcher-study configurations through one versioned result envelope, while retaining each engine’s native result schema and the standalone Superatom package/CLI.
- Keep QALC `.qalc` Hamiltonian bundles separate from Superatom solver-result reports; do not infer unit conversions or represent radial eigenstates as generic Hamiltonian matrices.
- Add upstream-toolkit and cross-engine parity regressions plus an isolated CI job. These changes are experimental and do not constitute a QALC 3.0.0 release.

## 2.0.0 release candidate — 2026-12-17

QALC 2.0.0 is an interoperability release, not a self-consistent ab-initio electronic-structure package.

- Adds import for Wannier90 HR/WSVEC and combined TB, PythTB 2.x periodic/finite models, finalized Kwant finite systems, dense/sparse NumPy and SciPy H/S matrices, and Matrix Market coordinate matrices.
- Adds .qalc bundle schema v2 with checksummed provenance and typed auxiliary arrays; preserves version-1 bundle loading.
- Adds CLI import, inspect, export and evaluate workflows, including supported new-k reconstruction from numeric Wannier90 and PythTB snapshots.
- Preserves explicit basis, unit, parameter, source and validation metadata where providers expose it; rejects unsupported source reconstruction rather than guessing.
- Includes experimental spin-chain exact diagonalization and a narrowly scoped Quimb DMRG2 comparison bridge; these are not general Hubbard, MPS or PEPS solvers.
- Keeps Python 3.10+ as the core requirement; PythTB, Numba and Quimb remain optional extras.
- Extends validation across Python 3.10–3.13, minimum dependencies, Windows/macOS core paths, live upstream providers, and installed source/wheel H/S round trips.

## 2.0.0 development — minimum dependency compatibility gate

- Add a dedicated Python 3.10 CI job that installs the declared minimum NumPy, SciPy, SymPy, Matplotlib, FastAPI, Pydantic, Uvicorn and HTTPX versions, verifies their exact installed versions, smoke-tests the CLI and runs the full regression suite.
- Raise the Pydantic lower bound to 2.0.2 because FastAPI 0.110.0 excludes Pydantic 2.0.0 and 2.0.1; the first jointly compatible minimum is 2.0.2.


## 2.0.0 development — complete manifest integrity

- Strengthen the new-bundle checksum from provenance metadata alone to the canonical manifest (excluding the integrity block), covering model descriptors, provenance, source-validation metadata and auxiliary-array declarations.
- Keep compatibility with version-1 bundles, earlier version-2 metadata-checksum bundles, and version-2 bundles predating metadata checksums.
- Add regressions for modified provenance and modified model-name rejection.


## 2.0.0 development — Matrix Market integer duplicate safety

- Normalize integer Matrix Market input to a real-valued parse stream before calling SciPy, because older SciPy releases coalesce duplicate COO coordinates in int64 during `mmread` itself. The source file is left unchanged and large files are copied to a temporary stream in bounded chunks.
- Promote values to QALC's complex128 numerical type before CSR conversion, reject non-finite duplicate sums, and test a duplicate integer coordinate summing to 2**63 across both current and minimum SciPy versions.


## 2.0.0 development — provenance integrity and platform portability

- Add a canonical SHA-256 checksum for JSON provenance metadata in newly saved `.qalc` bundles; reject stale or malformed metadata digests before accepting provenance.
- Preserve compatibility with version-1 bundles and earlier version-2 bundles that predate the metadata digest.
- Add Windows and macOS CI coverage for Hamiltonian operations, external adapters, bundle persistence and CLI workflows; both portability jobs passed in run 49467155229.
- Record that the portability checks cover core runtime paths, while the full optional-provider reference suite remains Ubuntu-hosted.


## 2.0.0 development — installed distribution round-trip and TBmodels cross-validation

- Extend packaging CI to exercise the installed wheel and source distribution through generalized complex H/S import, evaluation, sparse CSR export, re-import and re-evaluation; assert eigenvalues are preserved within 1e-12.
- Add pinned TBmodels 1.4.3 cross-reader checks for silicon Wannier90 HR and spin-orbit-coupled CrI3 HR+WSVEC, comparing full complex Bloch matrices and eigenvalues at six generic k-points per model.
- Record that both implementations read the same Wannier90 data: agreement validates interoperability, not independent DFT or experimental accuracy.
- Harden sparse CSC archive reconstruction against duplicate-entry overflow and test valid CSC conversion and overflow rejection.
- Main CI run 48983204035 passed all 10 jobs; each Python 3.10–3.13 suite ran 415 tests (15 skipped).

## 2.0.0 development — numeric PythTB source reconstruction

- Preserve numeric PythTB onsite and hopping amplitudes, orbital pairs, lattice translations, geometry and spin layout in a versioned auxiliary-array source snapshot.
- Materialize supplied scalar parameters when possible; record a matrix-only snapshot when source callables or unresolved parameter providers prevent faithful numeric reconstruction.
- Add verified numeric PythTB model reconstruction and extend `qalc evaluate --k-point` to periodic PythTB source bundles.
- Explicitly do not serialize user callables or symbolic source expressions; finite PythTB models remain matrix-only for new-k evaluation.


## 2.0.0 development — source-model reconstruction and evaluation

- Preserve numeric Wannier90 HR real-space hopping matrices, R vectors, degeneracies and optional WSVEC translations in typed auxiliary arrays with a versioned source-snapshot descriptor.
- Reconstruct and verify Wannier90 HR and combined TB models from `.qalc` bundles, including Cartesian position-operator arrays.
- Add `qalc evaluate` for stored finite/generalized matrices and new reduced k-points from serialized Wannier90 source models; PythTB new-k evaluation is not yet implemented on `main`.


## 2.0.0 development — sparse and Matrix Market matrix interchange

- Add `qalc import --matrix-format scipy_sparse_npz` for validated CSR/CSC sparse matrices and `--matrix-format matrix_market` for square coordinate-format matrices.
- Preserve complex Hamiltonians and optional generalized-overlap matrices through a separate `--overlap-input`; reuse the portable bundle's strict CSR/CSC array validation for sparse NPZ inputs.
- Preflight archive members and expanded-size budgets for sparse NPZ, and header, declared entries, file size and CSR pointer-memory needs for Matrix Market before parsing.
- Add regression coverage for generalized complex H/S import, CSR plus CSC input, Matrix Market array rejection, malformed ZIP members and resource limits.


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

## Unreleased

No unreleased entries.
