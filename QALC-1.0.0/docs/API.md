# QALC API reference

Start the local development service from the project root:

```bash
uvicorn main_api:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI documentation: `http://127.0.0.1:8000/docs`.

## `GET /health`

Returns service status, API version, unit convention, and supported models.

## `POST /simulate`

Returns a finite simulation report. Requests reject unknown fields and non-finite numeric values. User-supplied initial-state amplitudes are checked by the sentinel; they are not silently normalized.

### Models

| `model` | Description | Topology returned |
|---|---|---|
| `periodic_chain` | 1D periodic nearest-neighbor chain | `UNDEFINED` for the implemented 2D diagnostics |
| `mackay_peierls` | Finite 3D Mackay graph with orbital Peierls field | `UNDEFINED` for the current 2D Bott/local-marker/localizer stack |
| `surface_texture` | Adiabatically projected hopping on the outer Mackay surface | First Chern number of the real-space spinor line bundle, with explicit scope warning |

### Request fields

Values below reflect the Pydantic validation model in `main_api.py`.

| Field | Type | Default | Accepted range / meaning |
|---|---|---:|---|
| `model` | string | `periodic_chain` | One of the three model names above |
| `steps` | integer | 100 | 1–10,000 |
| `dt` | finite float | 0.05 | `0 < dt <= 1` in eV^-1 |
| `hopping_eV` | finite float | 0.1 | `0 < t <= 10` eV |
| `onsite_eV` | finite float | 0 | -100 to +100 eV |
| `n_sites` | integer | 16 | 4–256; used by `periodic_chain` |
| `lattice_spacing` | finite float | 1 | `0 < a <= 100` lattice units |
| `order` | integer | 1 | 1–3; Mackay shell order |
| `flux_density` | finite float | 0 | -10 to +10 radians per lattice-area unit in the model convention |
| `mass_offset` | finite float | 0 | -5 to +5; surface texture parameter; critical gap closures are rejected |
| `exchange_eV` | finite float | 30 | `0 < J <= 500` eV |
| `norm_tolerance` | finite float | 1e-10 | Positive sentinel threshold |
| `relative_energy_tolerance` | finite float | 1e-8 | Positive relative energy-drift threshold |
| `initial_state_real` | array of finite floats | omitted | Optional real part of initial state |
| `initial_state_imag` | array of finite floats | omitted | Optional imaginary part; must be supplied together with real part and have same length |

### Example: periodic chain

```json
{
  "model": "periodic_chain",
  "n_sites": 16,
  "hopping_eV": 0.1,
  "steps": 100,
  "dt": 0.05
}
```

### Example: finite Mackay Peierls cluster

```json
{
  "model": "mackay_peierls",
  "order": 2,
  "flux_density": 0.3,
  "hopping_eV": 0.1,
  "steps": 20,
  "dt": 0.02
}
```

The response explicitly reports the full 3D topological invariant as undefined in the current implementation.

### Example: outer-surface texture model

```json
{
  "model": "surface_texture",
  "order": 2,
  "mass_offset": 0.5,
  "exchange_eV": 30.0,
  "hopping_eV": 0.1,
  "steps": 20,
  "dt": 0.02
}
```

At the texture's gap-closing values, the API responds with HTTP 422 rather than returning an invariant for a gapless line bundle.

## QALC 3.0 multi-engine endpoints (development preview)

The QALC 3.0 integration branch adds a common engine catalog and execution interface to the local service:

- `GET /engines` lists registered first-party engines and their supported operations.
- `GET /engines/{engine_id}` returns one engine's model scope, version and optional-dependency status.
- `POST /engines/{engine_id}/run` validates an engine-specific JSON configuration and returns the common `qalc.engine-run-result` version-1 envelope.

Example QALC Core request:

```bash
curl -X POST http://127.0.0.1:8000/engines/qalc-core/run \
  -H "Content-Type: application/json" \
  -d '{"model":"periodic_chain","n_sites":8,"steps":3,"dt":0.02}'
```

Example Superatom request using the version-1 workflow schema:

```bash
curl -X POST http://127.0.0.1:8000/engines/superatom-ti/run \
  -H "Content-Type: application/json" \
  --data-binary @examples/superatom_ti_study.json
```

Example Furqan PDE request:

```bash
curl -X POST http://127.0.0.1:8000/engines/furqan/run \
  -H "Content-Type: application/json" \
  --data-binary @examples/furqan_navier_stokes.json
```

The outer envelope is common, but the native result schemas remain engine-specific: `qalc-core.simulation-result` and `superatom.run-results`. A Superatom execution requires the optional `qalc[superatom]` dependencies. The API performs no automatic unit conversion and preserves the native report. Invalid engine IDs return HTTP 404; invalid configurations or unavailable optional dependencies return HTTP 422 with a structured reason.

This interface is synchronous and intended for loopback research use. Long-running scans occupy the request worker; this is not a durable job queue or a production execution service. See [the QALC 3.0 architecture](QALC_3.0_SUPERATOM_INTEGRATION.md) for boundaries and release gates.

## `POST /experiments/run` — multi-engine experiment (QALC 3.0 preview)

Submit a version-1 `qalc.experiment` manifest containing a list of independent tasks. Each task names one of the three registered engines (`qalc-core`, `furqan`, `superatom-ti`) and supplies that engine's native configuration. QALC executes tasks with a bounded worker pool; Furqan calls serialize through one process-wide execution slot shared with direct engine requests. It returns one `qalc.experiment-run-result` report.

Example:

```bash
curl -X POST http://127.0.0.1:8000/experiments/run \
  -H "Content-Type: application/json" \
  --data-binary @examples/multi_engine_experiment.json
```

The report preserves input task order and includes task-level results/errors, durations, input fingerprint and result fingerprints. Machine-readable Draft 2020-12 contracts are provided in [`qalc-experiment-v1.schema.json`](schemas/qalc-experiment-v1.schema.json) and [`qalc-experiment-run-result-v1.schema.json`](schemas/qalc-experiment-run-result-v1.schema.json). The example manifest contains QALC Core, Superatom TI and Furqan tasks. Tasks are independent in schema v1: they do not consume one another's outputs. A task may expand a Cartesian grid using a `sweep` map from existing JSON Pointer paths to scalar value arrays; each expanded point has a stable ID and recorded override values. Typed artifacts include QALC Core, Superatom and Furqan scalar-diagnostics extractors. Automatic producer-to-consumer dataflow is provided separately by the dependency-aware DAG endpoint below; arbitrary engine-to-engine conversion is not implemented.

The route runs synchronously in the local API worker. There is no durable job queue, crash recovery or remote scheduler yet. Invalid manifests return HTTP 422; valid manifests return an experiment report even when one or more individual tasks fail.


- HTTP 422 is returned for schema errors, invalid physical parameters, incompatible initial-state dimensions, sentinel halts, non-finite inputs, and surface-texture gap closures.
- Sentinel errors include a machine-readable code and physical/numerical reason.
- Failed reports do not include a corrupt final state.
- Successful responses are serialized with strict JSON (`NaN` and infinity are disallowed).

## Deployment warning

The API is intended for local research use. It has no authentication, authorization, rate limiting, TLS termination, durable job queue, or production resource isolation. Bind to localhost unless you add and review those controls.

## POST /artifacts/validate — typed artifact validation (QALC 3.0 preview)

Submit one qalc.scientific-artifact version-1 record. The server returns the artifact ID/type and a stable SHA-256 fingerprint; it does not echo the potentially large payload.

    curl -X POST http://127.0.0.1:8000/artifacts/validate \
      -H "Content-Type: application/json" \
      --data-binary @artifacts/radial-state-study.json

The validator enforces the record contract and type-specific scientific metadata. See SCIENTIFIC_ARTIFACTS.md and schemas/qalc-scientific-artifact-v1.schema.json.

## POST /artifacts/extract/superatom-radial-eigensystem — explicit native extraction

Submit the complete common Superatom engine result and the calculation ID:

    {
      "calculation_id": "radial-state-study",
      "engine_run_result": {
        "...": "the complete qalc.engine-run-result record"
      }
    }

The response contains the typed artifact plus its SHA-256 fingerprint. This route only accepts a completed Superatom fd_eigensystem calculation. It verifies agreement between the common envelope and native report configuration hashes, recomputes the hash from the preserved normalized configuration, and checks engine-version consistency. It preserves the native result and does not perform a unit conversion or transform radial spinors into a different physical object.

The Furqan `furqan.pde-run-diagnostics` artifact is currently emitted by successful experiment ingestion and successful Furqan engine nodes in the research DAG; there is no dedicated single-run REST extraction route. Its payload is a scalar diagnostics summary, not a spatial field snapshot or solver certificate. These endpoints are experimental local-research interfaces. They do not provide authentication, durable storage, remote execution or production resource isolation.
## POST /artifacts/extract/qalc-core-validation — scoped validation extraction

Submit a completed QALC Core qalc.engine-run-result envelope as the JSON request body. The response contains a qalc.validation-report artifact plus its stable SHA-256 fingerprint.

The extractor verifies the normalized input configuration digest before reporting that the simulation completed and its configured numerical sentinel gates passed. Its scope is deliberately limited: this is not an independent physical validation, convergence certificate or experimental comparison.

## QALC Core scientific artifact endpoints (QALC 3.0 preview)

The following operations currently support the `periodic_chain` model only, because its one-orbital site ordering is explicitly documented and tested.

### `POST /artifacts/extract/qalc-core-wavefunction-state`

Submit a complete `qalc.engine-run-result` JSON envelope. The response includes the typed `qalc.wavefunction-state` artifact and its SHA-256. The extractor verifies the normalized input fingerprint, model identity, site count, propagation time and final-state vector dimension. It copies the native amplitudes and recorded norm/energy moments without renormalization or phase fixing.

### `POST /artifacts/extract/qalc-core-hamiltonian`

Submit the same complete engine-run envelope. The response includes a `qalc.hamiltonian.matrix` artifact and its SHA-256. The matrix is reconstructed through QALC Core's existing periodic-chain model builder using the exact normalized input whose SHA-256 is recorded in the run provenance. This is a reproducible reconstruction, not a matrix copied from the native report. The artifact records the site ordering, periodic boundary condition, orthonormal-site-basis convention and a Hermiticity residual.

### `POST /artifacts/analyze/diagonalize`

Submit a JSON object containing `hamiltonian_artifact` and optional numeric `tolerance`:

```json
{
  "hamiltonian_artifact": {
    "schema": "qalc.scientific-artifact"
  },
  "tolerance": 1e-10
}
```

The abbreviated record above is illustrative only; the endpoint requires a complete valid Hamiltonian artifact. The response contains separate `qalc.spectrum` and `qalc.eigensystem` artifacts and their hashes. It uses `numpy.linalg.eigh` only for an explicitly Hermitian Hamiltonian in an explicitly orthonormal basis. The output records the relative eigenpair residual and eigenvector orthogonality residual, as well as the eigenvector phase/degeneracy caveat.

Overlap matrices and generalized eigenproblems are rejected; the endpoint does not silently reduce `H c = E S c` to `H c = E c`. The periodic-chain basis mapping is not inferred for the Mackay-cluster or projected-surface models; those model-specific extractors remain future work.

CLI equivalents are `qalc artifact extract-qalc-core-wavefunction`, `qalc artifact extract-qalc-core-hamiltonian` and `qalc artifact diagonalize`. The Python API is documented in [SCIENTIFIC_ARTIFACTS.md](SCIENTIFIC_ARTIFACTS.md).


## `POST /workflows/run` — dependency-aware research workflow DAG (QALC 3.0 preview)

Submit a `qalc.workflow` v1 manifest to run engine and analysis tasks through an explicit dependency graph:

```bash
curl -X POST http://127.0.0.1:8000/workflows/run \
  -H "Content-Type: application/json" \
  --data-binary @examples/periodic_chain_dag_workflow.json
```

The example runs a QALC Core periodic-chain engine task, obtains its typed `qalc.hamiltonian.matrix` artifact, then passes that exact artifact to a dependent `diagonalize_hermitian` analysis task. The analysis response is represented in the workflow report as typed `qalc.spectrum` and `qalc.eigensystem` artifacts. The input reference records the producer task, artifact ID/type and SHA-256. The diagonalizer requires an explicitly orthonormal basis and checks eigenpair and orthogonality residuals.

The scheduler validates dependencies and rejects unknown task IDs, duplicate IDs and cycles before any engine executes. Independent ready tasks may run within the configured worker limit; Furqan engine nodes wait on the shared process-wide execution slot, while other engines use the thread pool. A downstream task is skipped if one of its prerequisites fails; completed task records are returned in manifest order. Successful Furqan nodes emit a terminal `furqan.pde-run-diagnostics` artifact containing scalar summaries and stability metadata, not spatial field arrays. Artifact-extraction skips/errors are reflected in the workflow status and execution summary.

Workflow v1 supports engine tasks plus one analysis operation (`diagonalize_hermitian`) consuming a `qalc.hamiltonian.matrix`. It does not support arbitrary engine-to-engine data conversion, generalized eigenproblems with overlap matrices, chained analysis nodes, remote scheduling or checkpoint/resume. Furqan diagnostics are terminal outputs and are not accepted as inputs to the current analysis node. A task dependency expresses execution/data availability; it does not claim physical coupling between QALC Core, Furqan and Superatom models.

The result contract is `qalc.workflow-run-result` v1. See `schemas/qalc-workflow-v1.schema.json` and `schemas/qalc-workflow-run-result-v1.schema.json`.
