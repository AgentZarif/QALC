# QALC scientific artifacts — schema v1

## Purpose

A scientific artifact is a typed, independently inspectable record of a scientific object or validation result. It is the future exchange boundary between engines and workflow tasks. A QALC artifact is not merely a NumPy array with a label: it carries the information required to interpret the data, including its producer, units, basis conventions, normalization, boundary conditions and provenance.

The Python API is in `qalc_engines.artifacts`:

- `create_artifact(...)` constructs and validates a record.
- `validate_artifact(record)` returns a strict-JSON normalized copy or raises `ArtifactValidationError`.
- `artifact_sha256(record)` returns a stable SHA-256 fingerprint of the complete normalized record.

The same validator is exposed through `qalc artifact validate --input artifact.json` and `POST /artifacts/validate`. The CLI can optionally write the normalized artifact with `--normalized-output`; the API returns the validation status, artifact identity/type and fingerprint without echoing potentially large payload arrays.

### Explicit native extraction: Superatom radial eigensystems

A completed `superatom-ti` engine result can be converted into a typed `superatom.radial-eigensystem` artifact only when the selected native calculation is an `fd_eigensystem` result with states present:

```python
from qalc_engines import extract_superatom_radial_eigensystem, run_engine

engine_result = run_engine("superatom-ti", superatom_study_configuration)
artifact = extract_superatom_radial_eigensystem(
    engine_result,
    calculation_id="radial-state-study",
)
```

The extractor copies the radial grid, energies and component arrays without numerical transformation. It carries over the solver's basis ordering, normalization convention, outer grid boundary label, model/sector metadata and source configuration digest. It also hashes the complete common engine-run envelope and records that as the artifact's source result. The native report remains unchanged and available in `engine_result`.

The same operation is available as:

```bash
qalc artifact extract-superatom-radial \
  --input results/superatom-engine-run.json \
  --calculation-id radial-state-study \
  --output artifacts/radial-state-study.json
```

The local API exposes `POST /artifacts/extract/superatom-radial-eigensystem` with a JSON object containing `engine_run_result`, `calculation_id`, and optional `artifact_id`. The CLI and API both call the same Python extractor and return the artifact's SHA-256 fingerprint.

This first extractor is intentionally narrow. It rejects a QALC Core result, unsupported native schema, other calculation operation, missing states or incomplete source metadata. It does not infer an inner boundary condition, convert units, canonicalize degenerate eigenvectors, or turn the radial spinors into a generic Hamiltonian/eigensystem artifact.

The formal JSON Schema is `docs/schemas/qalc-scientific-artifact-v1.schema.json`. The Python validator adds semantic checks (for example matrix shape, Hermiticity when declared, grid monotonicity and radial-state dimensions) that are not all expressible in the portable schema.

## Explicit native extraction: Furqan PDE run diagnostics

A Furqan engine result can be converted into a typed `furqan.pde-run-diagnostics` artifact:

```python
from qalc_engines import extract_furqan_pde_run_diagnostics, run_engine

engine_result = run_engine("furqan", {
    "solver_name": "reaction_diffusion",
    "params": {"nx": 16, "ny": 16},
    "total_time": 0.001,
    "target_dt": 0.0001,
    "max_steps": 100,
})
artifact = extract_furqan_pde_run_diagnostics(engine_result)
```

The artifact stores the native solver name, execution state, final time and step count, per-field scalar maximum/minimum summaries, verifier report, residual-history bounds, optional analytic error, and up to the last 50 native stability-log entries. It verifies the configuration fingerprint and hashes the complete engine-result envelope.

**This is a diagnostics summary, not a spatial field snapshot.** Furqan's native report currently returns scalar field summaries rather than full final field arrays; the extractor does not reconstruct or fabricate arrays. The full native report remains unchanged and available in the original engine result. Time and velocity units are explicitly marked as native user-defined units because the engine does not impose an SI unit system. Its residual callbacks are plugin-supplied and are not represented as formal proof or automatic certification.

The artifact is included automatically when a successful Furqan task is ingested from a `qalc.experiment-run-result`, and in successful Furqan engine nodes of the dependency-aware research workflow. A halted native run remains a failed task and is not ingested as a successful diagnostic artifact; its original engine envelope and halt reason remain preserved in the task result.

## Version 1 artifact types

| Type | Payload contract | Scientific context required |
|---|---|---|
| `qalc.hamiltonian.matrix` | Dense row-major square matrix; real values or explicit `{real, imag}` complex values; declared matrix kind and Hermiticity | Energy or matrix units; basis ordering |
| `qalc.eigensystem` | Eigenvalues and state-major eigenvectors | Energy units; basis ordering; normalization convention |
| `qalc.spectrum` | Energy values | Energy units |
| `qalc.observable-series` | Named scalar quantity with paired x/y arrays | x and y units |
| `qalc.wavefunction-state` | Complex amplitudes, time, norm, energy expectation and variance | energy/time/amplitude units; explicit basis dimension and ordering; normalization convention |
| `superatom.radial-eigensystem` | Radial grid, energies, and component-a/component-b radial state arrays | Energy and length units; radial basis ordering; normalization convention; boundary-condition metadata |
| `qalc.validation-report` | Explicit overall status and named checks | Optional validation scope and method metadata |
| `furqan.pde-run-diagnostics` | Native scalar field summaries, execution state, verifier report, residual bounds and stability log | Native user-defined time/velocity units; periodic-domain and solver-parameter conventions; explicit non-certification scope |

All records include an artifact ID, producer, timestamp and provenance. Provenance must identify a source configuration, source result, or one or more parent artifacts.

## Example: Superatom radial eigensystem

```python
from qalc_engines.artifacts import create_artifact, artifact_sha256

artifact = create_artifact(
    artifact_id="radial-benchmark-01",
    artifact_type="superatom.radial-eigensystem",
    producer={"engine_id": "superatom-ti", "engine_version": "0.14.0"},
    scientific_context={
        "units": {"energy": "eV", "length": "nm"},
        "basis": {
            "ordering": "(a(r_1), b(r_1), a(r_2), b(r_2), ...)",
            "components": ["a", "b"],
        },
        "normalization": {"convention": "discrete_sum_dr"},
        "boundary_conditions": {
            "inner": "regular_at_origin",
            "outer": "hard_wall",
        },
    },
    payload={
        "radial_grid": [0.0, 0.5, 1.0],
        "energies": [-0.1],
        "states": [{
            "component_a": [0.1, 0.2, 0.3],
            "component_b": [0.3, 0.2, 0.1],
        }],
    },
    provenance={"source_result_sha256": "<64-character lowercase SHA-256>"},
)
print(artifact_sha256(artifact))
```

The example is a schema illustration, not a published numerical result. Use the engine's actual units, basis ordering, normalization and boundary-condition conventions. Never copy the example conventions into a different solver without checking its method.

## Scientific integrity and v1 limits

1. **No implicit unit conversion.** Units are labels and semantic metadata, not conversion instructions. A conversion requires an explicit, tested transformation with source and target units.
2. **No basis guessing.** Shape equality does not establish basis equivalence. Ordering and normalization must be declared.
3. **No silent model coupling.** A QALC Hamiltonian, an overlap matrix and a Superatom radial eigensystem are distinct data types. An adapter must prove a mathematically meaningful mapping before one can consume another.
4. **No claim beyond the evidence.** Validation reports record what was actually checked. A passed software check does not imply physical validation or experimental agreement.
5. **JSON-first v1.** Matrix and state arrays are inline JSON. Large binary sidecars, chunked arrays, memory mapping and remote object stores are future work; they are not part of this schema version.
6. **Limited analysis only.** V1 includes one explicit ordinary Hermitian diagonalization path from a typed QALC Hamiltonian to spectrum/eigenpair artifacts. It does not support generalized eigenproblems with overlap matrices, general format converters, cross-engine model conversion, or artifact passing between dependent tasks.

Schema evolution must be additive within a version. Breaking semantic changes require a new schema version and migration guidance.

### Explicit native extraction: QALC Core validation reports

A completed QALC Core engine result can be represented as a typed qalc.validation-report using:

    from qalc_engines import extract_qalc_core_validation_report
    artifact = extract_qalc_core_validation_report(core_engine_result)

This records two narrow facts: the requested time propagation completed, and the configured numerical sentinel gates did not halt it. The artifact distinguishes the numerical sentinel gates (which did not halt the run) from the symbolic-law verifier's maximum residuals, and preserves the configured sentinel tolerances from the normalized input. Its passed status is explicitly scoped to execution, sentinel and symbolic-law checks; it is not physical validation, a convergence certificate, or experimental agreement.

The same extraction is available as:

    qalc artifact extract-qalc-core-validation \
      --input results/qalc-core-engine-run.json \
      --output artifacts/qalc-core-validation.json

The local API route is POST /artifacts/extract/qalc-core-validation. It accepts the complete qalc.engine-run-result JSON envelope and returns the artifact plus its SHA-256 fingerprint. The extractor recomputes the configuration fingerprint from the preserved input before producing the artifact.
## QALC Core periodic-chain artifacts and spectral analysis

A completed QALC Core periodic-chain run now supports two explicit records:

1. `extract_qalc_core_wavefunction_state(engine_result)` copies the final state amplitudes, time, norm, expected energy and energy variance from the native report. V1 accepts only `periodic_chain`, because that model has a documented one-orbital, ascending-site basis. The extractor does not renormalize the vector, rotate phases or otherwise change the native amplitudes.
2. `extract_qalc_core_hamiltonian_matrix(engine_result)` reconstructs the periodic-chain Hamiltonian by calling the QALC Core model builder with the normalized input configuration preserved in the run envelope. It first recomputes and checks the configuration SHA-256, then records the reconstructed matrix and its Hermiticity residual. This is a deterministic reconstruction from provenance-bearing inputs, not a matrix copied from the original native report.

The local API routes are:

- `POST /artifacts/extract/qalc-core-wavefunction-state`
- `POST /artifacts/extract/qalc-core-hamiltonian`

The matching CLI commands are:

```bash
qalc artifact extract-qalc-core-wavefunction \
  --input outputs/qalc-core-engine-run.json \
  --output artifacts/final-wavefunction.json

qalc artifact extract-qalc-core-hamiltonian \
  --input outputs/qalc-core-engine-run.json \
  --output artifacts/periodic-chain-H.json
```

The Hermitian matrix artifact can then be diagonalized:

```python
from qalc_engines import diagonalize_hermitian_hamiltonian_artifact

spectrum, eigensystem = diagonalize_hermitian_hamiltonian_artifact(
    hamiltonian_artifact,
    tolerance=1e-10,
)
```

This operation emits `qalc.spectrum` and `qalc.eigensystem` artifacts. It records the eigenpair relative residual and eigenvector orthogonality residual, plus the NumPy solver method and eigenvector phase-gauge caveat. It uses `numpy.linalg.eigh` only for an explicitly Hermitian Hamiltonian represented in an orthonormal basis. Overlap matrices and generalized eigenproblems are rejected; they are not silently treated as ordinary Hermitian eigenproblems.

The analysis endpoint is `POST /artifacts/analyze/diagonalize`; the CLI is:

```bash
qalc artifact diagonalize \
  --input artifacts/periodic-chain-H.json \
  --spectrum-output artifacts/periodic-chain-spectrum.json \
  --eigensystem-output artifacts/periodic-chain-eigenpairs.json
```

This first extractor does not claim a generic basis map for Mackay-cluster or projected-surface models. Those QALC Core models can still produce their scoped validation artifact; the basis-dependent state/matrix extractors explicitly skip them until their geometry-to-basis ordering is published and tested.

## Local content-addressed artifact store (QALC 3.0 development)

The local store adds a durable-by-file, content-addressed layer around validated v1 artifacts. It is deliberately small and inspectable: one `store.json` index and one canonical JSON object per artifact under `objects/<sha256>.json`.

Python API:

```python
from qalc_engines import ArtifactStore

store = ArtifactStore("research-project/artifacts")
saved = store.put(artifact)
loaded = store.get(saved["sha256"])
entries = store.list()
integrity = store.verify()
```

CLI:

```bash
# Validate and write an artifact object into the store.
qalc artifact put --store research-project/artifacts \
  --input artifacts/radial-state-study.json

# List metadata without loading array payloads.
qalc artifact list --store research-project/artifacts

# Retrieve by the exact content hash and revalidate it.
qalc artifact get --store research-project/artifacts \
  --sha256 <64-character-sha256> \
  --output artifacts/restored-radial-state-study.json

# Verify every indexed object and detect orphaned files.
qalc artifact verify --store research-project/artifacts
```

The store deduplicates byte-equivalent normalized artifact records by their canonical SHA-256. Retrieval recomputes the artifact fingerprint and compares the artifact identity/type/producer/timestamp against the manifest. Verification distinguishes corrupted or missing indexed objects from unindexed orphan files. Writes use a temporary file and atomic replacement; the object is written before the manifest, so an interrupted write can leave a detectable orphan rather than a manifest entry pointing to a partial file.

The store is local and serializes cooperating writers across threads and local processes with advisory OS-level locks. This is not a database transaction, distributed lock, network-filesystem guarantee, or protection against a hostile process with write access. There is no remote synchronization, user permission model, encryption, backup strategy, or distributed object store. Large arrays remain inline JSON; checksummed binary sidecars and scalable storage are future work.

## Project persistence for dependency-aware workflows

A local research project can preserve a `qalc.workflow-run-result` alongside ordinary `qalc.experiment-run-result` records:

```python
from qalc_engines import ProjectWorkspace, run_research_workflow

workspace = ProjectWorkspace.open("research/my-project")
result = run_research_workflow(workflow_manifest)
saved = workspace.add_workflow_result(result)
audit = workspace.verify()
```

The project writes the complete workflow result under `workflows/<workflow-id>/result.json`, stores all task output artifacts in the shared content-addressed store, and adds one workflow entry to `qalc-project.json`. The index records the workflow result/input fingerprints, task outcome counts and typed artifact references.

Before accepting a result, the workspace verifies the workflow input-manifest hash, task IDs/order/dependency map, engine-result hashes and every output artifact digest. A successful analysis task must reference an artifact with the exact ID and SHA-256 produced by one of its declared dependencies. The verifier repeats these checks against the preserved result and store, detecting tampered workflow records, artifact files or producer/consumer references.

The `qalc.research-project` v1 schema has an optional `workflows` index and accepts both the older two-directory layout and the newer layout containing `workflows/`. Project manifests created before workflow persistence remain readable and are normalized to an empty workflow list in memory. The local workspace serializes cooperating writers across threads and local processes with advisory OS-level locks on supported local filesystems; it is not a distributed lock or hostile-user security boundary.

## Experiment-to-store ingestion

The ingestion API connects the multi-engine experiment runner to the artifact store:

```python
from qalc_engines import ArtifactStore, ingest_experiment_artifacts

report = ingest_experiment_artifacts(
    experiment_result,
    ArtifactStore("research-project/artifacts"),
)
```

Or ingest a saved result from the CLI:

```bash
qalc experiment ingest-artifacts \
  --input outputs/joint-study.json \
  --store research-project/artifacts \
  --output outputs/joint-study-ingestion.json
```

The ingestion process verifies the experiment's preserved input-manifest fingerprint, checks task order and execution status, and recomputes each successful task's common engine-result fingerprint before extracting anything. Current extractors are intentionally limited to:
- A QALC Core validation report for completed runs, with its scope restricted to propagation completion, configured sentinel non-halt and symbolic-law verification.
- For `periodic_chain` only: the final wavefunction, a Hamiltonian reconstructed from the hash-verified normalized input, and the spectrum/eigensystem obtained by the checked ordinary-Hermitian diagonalization function. Other QALC Core geometries retain their validation artifact and receive an explicit basis-extraction skip.
- One Superatom radial eigensystem artifact per completed `fd_eigensystem` calculation with states found.

Unsupported Superatom operations and source tasks that failed are recorded as skips. Per-task extraction or storage errors are retained in the ingestion report; successfully stored artifacts remain available. Repeated ingestion of the same experiment result deduplicates identical artifacts by SHA-256. The source experiment JSON is never modified.

The report uses `qalc.experiment-artifact-ingestion` v1 and is defined in `docs/schemas/qalc-experiment-artifact-ingestion-v1.schema.json`. Its status is `ingested`, `partial`, `no_artifacts` or `failed`. This is an explicit post-run ingestion operation, not automatic task dataflow: artifacts are not passed between engines, and no physical coupling is inferred.
