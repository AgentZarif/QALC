# QALC 3.0.0 — research platform vision and technical roadmap

**Product direction:** a unified research environment for computational physics  
**Release target:** QALC 3.0.0  
**Status:** active engineering roadmap; not a release declaration

## 1. The ambition

QALC should grow from a collection of useful numerical programs into a research platform that lets scientists compose specialist physics engines, run coordinated experiments, inspect numerical evidence, and reproduce results without losing the scientific assumptions of each solver.

The long-term product is best understood as a **research operating environment for computational physics**:

- A scientist describes the experiment once.
- QALC dispatches individual calculations to the appropriate specialist engines.
- Each engine keeps ownership of its physical model and numerical method.
- QALC coordinates execution, data exchange, validation, provenance, and analysis.
- The final experiment record is inspectable and reproducible by another researcher.

The core product thesis is not “one solver that does everything”. It is a trustworthy orchestration and evidence layer that allows a growing ecosystem of focused solvers to work together.

## 2. Who the platform is for

The initial users are researchers and advanced students working with model Hamiltonians, lattice and topological systems, finite quantum structures, continuum spherical topological-insulator models, and numerical-method validation.

The product should serve three related workflows:

1. **Exploration:** formulate a model, sweep parameters, inspect spectra and observables.
2. **Verification:** test convergence, compare independent methods, record residuals and limitations.
3. **Research production:** preserve the exact experiment configuration, software versions, inputs, artifacts and analysis needed to reproduce a result.

The platform should prioritize local-first scientific use, modest hardware, open formats, and transparent numerical behavior before adding hosted infrastructure.

## 3. Product pillars

### A. Multi-engine computing

A stable engine contract makes specialist solvers discoverable and executable through one interface. QALC Core, Furqan, and Superatom TI are the first engines. Future engines may be added only when their model scope, dependencies, inputs, outputs, units and validation evidence are explicit.

**Acceptance target:** a researcher can inspect an engine, validate its requirements, launch it from the CLI, Python API or local service, and receive a standard outer result record without losing the engine's native report.

### B. Experiment orchestration

An experiment is a versioned manifest containing multiple engine tasks, execution policy and metadata. QALC should support bounded concurrency, partial-failure reporting, deterministic result ordering, sweeps, replicates and eventually dependency-aware workflows.

**Implemented prototype in this branch:** schema `qalc.experiment` v1 runs tasks in a bounded thread pool while Furqan executions wait for one shared process-wide slot. QALC Core, Furqan, and Superatom can be launched within the same experiment; non-Furqan tasks remain concurrent with one another and with a single active Furqan run. Each task may declare a Cartesian sweep over existing JSON Pointer paths; QALC expands it into stable, independently scheduled variants and stores each variant's overrides and configuration hash. Every task retains its native result envelope. The report also embeds the complete normalized input manifest, engine version when available, result hashes and Python/runtime platform metadata.

**Important boundary:** v1 tasks are independent. They can run at the same time and be inspected together, but this does not claim that one solver's output is a physically valid input to the other.

### C. Typed scientific artifacts

The next architectural layer is an artifact model for scientific objects such as Hamiltonians, overlap matrices, basis descriptors, eigenpairs, radial eigensystems, spectra, observables, parameter grids, convergence tables and validation reports.

Artifacts must carry enough metadata to interpret them: dimensions, basis ordering, units, conventions, boundary conditions, normalization, source engine, software version and validation status. Converters must be explicit, typed, and tested. Unknown metadata must not be guessed.

**Implemented 3.0-C artifact layer:** the `qalc.scientific-artifact` v1 record and Python API cover eight types: Hamiltonian matrices (including explicit complex entries), discrete eigensystems, spectra, observable series, QALC Core wavefunction states, Superatom radial eigensystems, Furqan PDE run diagnostics and validation reports. Validation covers strict JSON, provenance fingerprints, required semantic metadata, matrix dimensions/Hermiticity where declared, eigenvector dimensions, radial-grid/state consistency and Furqan execution/stability-diagnostic consistency. A Draft 2020-12 JSON Schema and artifact guide are included. Explicit extractors cover non-interchangeable outputs: Superatom `fd_eigensystem` results become `superatom.radial-eigensystem` artifacts; completed QALC Core runs produce scoped validation records and, for `periodic_chain`, wavefunction/Hamiltonian artifacts; Furqan reports produce scalar diagnostic summaries with verifier and stability-log metadata. The Furqan artifact is not a spatial field snapshot and does not certify PDE correctness. The extractors preserve native results and source hashes. The local content-addressed JSON store provides `ArtifactStore.put/get/list/verify`, canonical SHA-256 object paths, a versioned index, atomic writes, deduplication, retrieval-time hash/metadata validation and orphan detection. Cooperative advisory OS-level locks serialize local-process writers; they are not distributed locks or network-filesystem transactions. Remote sync, binary sidecars and cross-engine conversion remain future work.

Existing formats remain distinct:
- `.qalc` is a validated Hamiltonian/overlap model bundle.
- `qalc.engine-run-result` is a single engine execution envelope.
- `qalc.experiment-run-result` is a multi-task experiment report.

A future artifact container may reference these records and large binary arrays without forcing unlike data into one file format.

### D. Scientific verification and evidence

Research-grade behavior means more than passing unit tests. QALC should make numerical assumptions and evidence visible.

Required capabilities include:
- reference benchmarks and cross-method checks;
- grid, basis, finite-size and solver convergence reports where applicable;
- residuals, symmetry checks and conservation diagnostics;
- uncertainty and ensemble summaries when the calculation supports them;
- warnings for incomplete scans, uncertified roots, truncated spectra and uncontrolled approximations;
- provenance hashes and machine-readable validation summaries.

QALC must distinguish software correctness, numerical convergence, independent physical validation and experimental agreement. They are not interchangeable.

### E. Researcher workspace and ecosystem

The stable foundation should be a Python API, CLI, local HTTP API, documented schemas and open examples. **A local project workspace is now implemented in this branch:** `qalc project init/run/add-experiment/list/verify` preserves independent experiment runs, and `qalc project run-workflow/add-workflow/list-workflows` preserves dependency-aware DAG runs in the same project directory. The project manifest indexes experiment and workflow results, ingestion reports and a content-addressed artifact store. Workflow persistence verifies the original input-manifest hash, each engine-result hash, every output artifact digest, the dependency map and the exact producer artifact ID/SHA-256 consumed by successful analysis nodes. Its `workflows` index is additive and optional so older v1 project manifests remain readable.

This is a CLI/Python workspace foundation, not yet a graphical environment. Notebooks, visualization, shared registries, remote execution and team collaboration remain future work. These user-facing layers must call the same orchestration and artifact APIs; a future graphical interface should not become a separate numerical implementation.

## 4. System architecture

The intended architecture has six layers:

1. **Research interfaces:** CLI, Python API, notebooks, local HTTP API and eventually a graphical workspace.
2. **Experiment orchestrator:** manifest validation, task scheduling, concurrency limits, retries, status tracking, caching and workflow graphs.
3. **Engine registry and adapters:** capability declarations, dependency checks, schema validation, dispatch and native-result preservation.
4. **Scientific artifact layer:** typed objects, units, basis/convention metadata, checksums and explicit format converters.
5. **Physics engines:** independent specialist numerical implementations such as QALC Core and Superatom TI.
6. **Verification and provenance:** benchmarks, convergence reports, independent reference comparisons, run manifests and reproducibility audits.

Physics engines should not import one another's private implementation details. Cross-engine communication should pass through documented artifact schemas or adapters.

## 5. Current implementation versus the target

| Capability | Current branch state |
|---|---|
| QALC Core, Furqan and Superatom registry | Implemented |
| Common single-engine result envelope | Implemented |
| CLI and local API dispatch | Implemented |
| Superatom source pinning, license and regression parity | Implemented |
| Multi-engine experiment manifest v1 | Implemented in code; CI validation pending |
| Concurrent independent tasks | Implemented with bounded thread pool |
| Partial failure and ordered results | Implemented |
| Input/result SHA-256 fingerprints | Implemented |
| Typed artifact record and validation API (eight types) | Implemented; semantic validation and published schema have regression coverage |
| Explicit Superatom radial eigensystem extraction | Implemented; native fields and provenance are checked |
| Scoped QALC Core validation-report extraction | Implemented; source fingerprints and scope caveats are checked |
| Periodic-chain QALC Core wavefunction and Hamiltonian artifacts | Implemented; configuration fingerprints and native report metadata are cross-checked |
| Hermitian spectrum/eigenpair derivation with residual checks | Implemented for ordinary Hermitian matrices in orthonormal bases; generalized overlap problems are rejected |
| General QALC Core observable/eigensystem extraction and typed cross-engine artifact exchange | Not implemented |
| Dependency-aware typed-artifact workflow DAG (one analysis operation) | Implemented with explicit typed references and failure-propagation regression coverage |
| Portable local project workspace and CLI | Implemented with cooperative local interprocess locks; current-head CI must be checked separately |
| Basic Cartesian JSON-Pointer sweep expansion | Implemented in experiment schema v1; no aggregate/uncertainty manager yet |
| Persistent run database, checkpoints and resume | Not implemented |
| Remote/distributed execution | Not implemented |
| Team workspace and hosted control plane | Long-term product direction |

The present experiment runner is synchronous and in-memory. Furqan tasks wait on the shared process-wide run slot; other engines use bounded thread-pool concurrency. It does not yet provide durable queues, process isolation, crash recovery, checkpoints, hard wall-clock termination or distributed scheduling. Thread-pool concurrency is an initial local execution mechanism, not the final high-performance-computing architecture.

## 6. Engineering roadmap

### Milestone 3.0-A — multi-engine foundation

- Maintain a namespaced, pinned Superatom engine with explicit upstream provenance.
- Keep QALC Core and Superatom native models and warnings separate.
- Provide a common engine registry, adapter contract and result envelope.
- Preserve existing QALC commands, model bundles and standalone Superatom operation.

**Gate:** engine and packaging tests pass on supported Python versions and platforms.

### Milestone 3.0-B — experiment orchestration

- Version the `qalc.experiment` manifest and validate it strictly.
- Run multiple independent engine tasks concurrently with bounded worker counts.
- Preserve task order, per-task timing, failures, native reports and hashes.
- Expose one experiment command and one API endpoint.
- Demonstrate a joint QALC Core + Superatom experiment.

**Gate:** tests prove actual overlap of task execution, deterministic result ordering, partial-failure behavior, strict JSON output and successful execution of both real engines.

### Milestone 3.0-C — scientific artifact contracts

- [x] Define a v1 artifact envelope, supported type registry, Python validation API and formal JSON Schema.
- [x] Specify unit, basis-ordering, normalization, boundary-condition and provenance metadata for the first artifact families.
- [x] Validate dense real/complex matrix dimensions and declared Hermiticity, discrete eigenpair dimensions, and Superatom radial-grid/state dimensions.
- [x] Extract Superatom finite-difference radial eigensystems with source hashes and native conventions preserved.
- [x] Extract scoped QALC Core completion/sentinel validation reports with source hashes.
- [x] Extract the final periodic-chain wavefunction with its exact site basis, units, norm and source hashes.
- [x] Reconstruct the periodic-chain Hamiltonian from the hash-verified normalized input, preserving the distinction between reconstructed and native-reported data.
- [x] Add an explicitly scoped ordinary-Hermitian diagonalizer that emits spectrum and eigenpair artifacts with eigenpair/orthogonality residuals.
- [ ] Extract model-specific wavefunctions/Hamiltonians for Mackay-cluster and projected-surface bases.
- [ ] Add generalized eigenproblem analysis requiring a matching, validated overlap artifact.
- [ ] Add cross-engine converters only when physical/model compatibility is demonstrated.
- [x] Add a local content-addressed JSON store with object hashes, atomic writes, deduplication and integrity verification.
- [x] Add explicit experiment-result ingestion into the local artifact store with source-hash checks and per-task ingestion reports.
- [ ] Add multi-process transactional coordination and crash-recovery policy.
- [ ] Introduce checksummed binary sidecars for large arrays rather than bloating JSON reports.

**Current status:** the typed record/validation layer, Superatom radial extraction, QALC Core validation and periodic-chain state/Hamiltonian extraction, residual-checked ordinary Hermitian diagonalization, and Furqan scalar PDE diagnostics extraction are implemented. Experiment ingestion stores supported QALC Core, Furqan and Superatom artifacts with source fingerprints. Other QALC Core geometries remain explicitly unsupported for basis-dependent extraction. The content-addressed store, experiment ingestion and local project workspace remain local-first and use cooperative local interprocess file locks. Cross-engine exchange/dataflow, generalized eigenproblems with overlap matrices, scalable binary storage and distributed transactions are not implemented.

**Historical validation snapshot:** earlier development heads passed a complete CI matrix; that evidence does not certify the current branch head. Current release sign-off must use one immutable head SHA with all required jobs complete, plus a current numerical and release audit.

**Gate:** every supported artifact round-trips with metadata intact; unsupported conversions fail loudly.

### Milestone 3.0-D — reproducible parameter studies

- Add parameter-grid and ensemble manifests.
- Record random seeds, replicate identities, solver settings and environment metadata.
- Add convergence and stability summaries appropriate to each engine.
- Support deterministic re-running of a selected task or parameter point.

**Gate:** benchmark studies can be reconstructed from their manifests and their numerical evidence is included in machine-readable reports.

### Milestone 3.0-E — dependency-aware research workflows

- [x] Publish a separate `qalc.workflow` v1 DAG manifest and `qalc.workflow-run-result` v1 result contract, preserving experiment v1 semantics.
- [x] Validate task IDs, dependency references, duplicate dependencies and cycles before execution.
- [x] Schedule independent ready nodes with bounded concurrency and preserve manifest order in reports.
- [x] Add an explicit typed-artifact input from a producer task to a downstream analysis node.
- [x] Support the first downstream operation: diagonalize a producer's validated, explicitly orthonormal QALC Core periodic-chain Hamiltonian into spectrum/eigenpair artifacts.
- [x] Record dependency failures as downstream skips, and include artifact extraction skips/errors in workflow status.
- [ ] Add a broader analysis-operation registry with explicit typed input/output contracts.
- [ ] Add safely composable multi-stage analyses and a compatibility matrix for artifact inputs.
- [ ] Support resumable execution, checkpointing and content-addressed task caching.
- [ ] Make large-array sidecars and resource-aware scheduling available to graph nodes.

**Current status:** the first dependency-aware task DAG is implemented with dedicated schema, scheduler and project-lineage tests. It schedules independent ready nodes within bounded worker limits, while Furqan tasks wait on the shared process-wide slot. It checks dependency cycles before execution, preserves manifest order, skips downstream work after dependency failure, and includes artifact-extraction errors/skips in overall result status. Historical CI run IDs are not release evidence for the current head.

The current DAG supports one analysis operation and ordinary Hermitian Hamiltonians in explicitly orthonormal bases only. Generalized eigenproblems, arbitrary engine-to-engine converters, chained analysis nodes, checkpoint/resume and distributed scheduling remain future work.

**Gate:** a multi-stage workflow can be interrupted, resumed and independently audited without changing its scientific inputs.

### Milestone 3.0-F — research-grade release and researcher experience

- [x] Add a portable local project manifest and `ProjectWorkspace` Python API.
- [x] Add `qalc project init/run/add-experiment/list/verify` workflows over the existing experiment, ingestion and artifact-store contracts.
- [x] Add `qalc project run-workflow/add-workflow/list-workflows` to persist DAG results and all typed outputs in the same project workspace.
- [x] Cross-check workflow input and engine hashes, task dependencies, artifact fingerprints, and producer-to-consumer artifact references during project verification.
- [x] Keep the `workflows` index optional and support the older v1 project manifest/layout.
- [x] Publish the backward-compatible project-manifest JSON Schema and document project integrity verification.
- [ ] Complete an independent scientific-software audit and threat/resource review.
- [ ] Publish final API, schema, engine-author and experiment-author documentation.
- [ ] Provide notebooks, structured reports and publication-ready tabular exports.
- [ ] Audit attribution, licenses, citations, supported platforms and failure messages.
- [ ] Freeze schemas and migration policies for the 3.0 line.

**Current status:** the original experiment-only project workspace passed its full end-to-end and packaging checks in [CI run 50725490660](https://github.com/AgentZarif/QALC/actions/runs/50725490660). Workflow-result persistence, workflow-lineage verification, CLI commands and the backward-compatible manifest extension are now implemented with dedicated tests and installed-wheel smoke coverage; this extension is awaiting its own full CI run. The workspace uses cooperative advisory local interprocess file locks; it is not a distributed transaction, team-collaboration service or hosted platform.

**Gate:** the release candidate passes all automated tests, packaging checks, external reference tests, representative experiment reproductions and an explicit scientific-scope review.

## 7. Product strategy and long-term moat

The defensible product should be the combination of:

- a growing catalogue of specialist engines;
- validated adapters and typed scientific artifact contracts;
- reproducible experiment orchestration;
- a high-quality library of numerical benchmarks and validation records;
- a researcher-friendly interface that remains open and scriptable.

A possible future business model is an open scientific engine/workflow core complemented by optional hosted collaboration, managed compute, team experiment registries and institutional support. That is a later hypothesis to validate with actual researchers, not a reason to lock core data formats or basic reproducibility behind a service.

The platform should earn trust by being useful on a laptop first. Remote clusters, paid compute, multi-user permissions and hosted storage should be built only after the local scientific contracts are stable.

## 8. Scientific integrity rules

- Never claim ab-initio, DFT, Hartree–Fock, many-body or experimental capabilities that are not implemented and validated.
- Never silently coerce units, basis conventions, boundary conditions, observables or physical models.
- Never call a finite-grid candidate a certified eigenvalue or claim spectral completeness without evidence.
- Preserve original solver reports and warnings.
- Report software validation, numerical convergence, independent physical validation and experiment separately.
- Prefer a small number of well-validated engine integrations over a large catalogue of shallow wrappers.

## 9. Release policy

QALC 3.0.0 is a research-platform release target, not a version-number milestone to rush. The package version remains on the 2.0.0 release-candidate baseline while this work is developed on `qalc-3.0.0/superatom-integration`.

No version bump, release tag or publication should happen until the experiment runner, artifact contracts, reproducibility gates and independent scientific-software audit have been completed. The draft pull request is the review surface; it is not permission to merge an unfinished platform into the stable baseline.


### Furqan integration note

The unified-engines development branch vendors the Furqan Navier–Stokes and
Gray–Scott solvers behind the common engine contract. Furqan native reports
are preserved, but dedicated typed-artifact extractors for PDE fields and
observables remain future work. The adapter's resource policy is not a
security sandbox or wall-clock limit; see [Furqan engine safety and scope](FURQAN_ENGINE.md).
