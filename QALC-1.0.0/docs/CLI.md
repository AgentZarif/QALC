# QALC command-line interface

The `qalc` command provides a direct local workflow for the built-in finite-system models. It calls the same validated simulation path as the FastAPI endpoint, so the CLI does not implement a second numerical solver.

## Install

From the `QALC-1.0.0` project directory, install the project into an active Python 3.10+ environment:

```bash
python -m pip install -e .
```

The installation registers the `qalc` command.

## List models

```bash
qalc models
qalc models --json
```

The catalogue includes:

- `periodic_chain`: a one-dimensional periodic nearest-neighbour tight-binding chain. The current two-dimensional topology diagnostics are not defined for this model.
- `mackay_peierls`: a finite three-dimensional Mackay icosahedral graph with orbital Peierls phases. QALC does not report a full three-dimensional bulk Chern invariant for it.
- `surface_texture`: an adiabatically projected outer-surface spin-texture model. Its reported first Chern number belongs to the surface spinor line bundle, not the full three-dimensional cluster.

## Run a simulation

A small periodic-chain simulation:

```bash
qalc run --model periodic_chain --n-sites 16 --steps 100 --dt 0.05
```

Write the strict-JSON result to a file:

```bash
qalc run --model periodic_chain --n-sites 16 --steps 100 --dt 0.05 --output outputs/chain.json
```

A JSON request file can also be used. Explicit CLI options override the corresponding values in the file:

```bash
qalc run --request examples/periodic_chain_request.json --output outputs/chain.json
```

The request schema is the same as `POST /simulate`; see [the API reference](API.md) for field ranges and model-specific parameters. Invalid requests or sentinel halts produce a nonzero exit code and a structured error on standard error. QALC never silently normalizes a user-supplied initial state.

## Start the local API

```bash
qalc serve
```

The default bind address is `127.0.0.1:8000`. The interactive API documentation is available at `http://127.0.0.1:8000/docs` while the service is running.

The service is a local research/development API, not a hardened public server. It does not provide authentication, rate limiting, TLS termination, durable job scheduling, or production resource isolation. Keep the default loopback bind unless those controls have been added and reviewed.


## Evaluate a saved model

Compute eigenpairs from a saved bundle, or reconstruct a Wannier90 real-space model and evaluate it at a new reduced-coordinate k-point:

```bash
qalc evaluate model.qalc
qalc evaluate wannier90.qalc --k-point 0.25,0,0 --eigenpairs 8
qalc evaluate model.qalc --which LA --eigenpairs 4 --output spectrum.json
```

Without `--k-point`, QALC solves the validated matrix stored in the bundle, including a generalized `H c = E S c` problem when an overlap matrix is present. With `--k-point`, the current implementation reconstructs a serialized Wannier90 HR or combined TB source snapshot, verifies that it reproduces the originally imported matrix, and computes a new Bloch matrix. Combined TB bundles also report the Frobenius norms of their three Cartesian Bloch position-operator components.

This command does not convert energy units or infer missing basis labels. New-k-point reconstruction is supported for serialized Wannier90 HR/TB and numeric PythTB snapshots. PythTB reconstruction restores the materialized numeric onsite/hopping model only; user callables and symbolic parameter expressions are not serialized. Finite PythTB models have no new-k evaluation, and finite Kwant plus generic matrix imports are evaluated at their stored matrix only.

## Export matrices for other software

Export a validated bundle as dense NumPy H/S, SciPy sparse CSR NPZ, or Matrix Market coordinate matrices:

```bash
qalc export model.qalc --matrix-format dense_npz --output model-matrices.npz
qalc export model.qalc --matrix-format scipy_sparse_npz --output H.npz
qalc export model.qalc --matrix-format scipy_sparse_npz --output H.npz --overlap-output S.npz
qalc export model.qalc --matrix-format matrix_market --output H.mtx --overlap-output S.mtx
```

Dense NPZ stores `H` and optional `S` in the same archive. Sparse NPZ and Matrix Market use separate files; when a bundle has an overlap matrix, `--overlap-output` is required so that the generalized problem `H c = E S c` is not silently reduced to an ordinary eigenproblem. Dense conversion is guarded by a 512 MiB default combined H/S allocation estimate; set `--max-dense-bytes` to a larger positive limit only when memory is available.

An optional `--metadata-output` JSON sidecar records the source provider, model name, import metadata, output files and a list of auxiliary arrays that were not included in the matrix export. It preserves provenance only: source-model snapshots and auxiliary numeric arrays remain in the original `.qalc` bundle. Outputs are staged beside their destinations before replacement. Each individual replacement is atomic, but replacing multiple output files is not one filesystem transaction; retain the source bundle as the complete, authoritative artifact.

The exporter refuses to overwrite its source bundle, rejects colliding output paths, checks filename suffixes and requires explicit `--overwrite` for existing destinations.

## QALC 3.0 multi-engine preview

The QALC 3.0 integration branch adds a common engine registry while retaining the existing QALC Core command family.

List the registered engines and inspect the Superatom engine contract:

```bash
qalc engines --json
qalc engine info superatom-ti --json
```

Install the optional Superatom dependencies from the QALC project root:

```bash
python -m pip install -e ".[superatom]"
```

Run either engine through the common interface. QALC Core uses the same request schema as `POST /simulate`; Superatom uses its native version-1 study configuration:

```bash
qalc engine run qalc-core --config examples/periodic_chain_request.json --output results/core-study.json
qalc engine run superatom-ti --config examples/superatom_ti_study.json --output results/superatom-study.json
```

Both results use schema `qalc.engine-run-result` version 1. Their native payloads remain engine-specific: `qalc-core.simulation-result` for Core and the complete `superatom.run-results` report for Superatom. The adapter preserves units, basis/radial-grid conventions, provenance and scientific warnings; it does not convert units or silently create a QALC `.qalc` Hamiltonian bundle. The same registry and dispatch are exposed by the local API as `GET /engines`, `GET /engines/{id}`, and `POST /engines/{id}/run`. The original `qalc run/import/inspect/evaluate/export` commands remain supported.

Run a joint experiment from one manifest:

```bash
qalc experiment run --config examples/multi_engine_experiment.json --output results/joint-study.json
```

The version-1 `qalc.experiment` manifest contains metadata, an execution policy and a list of independent engine tasks. A task may also define a Cartesian `sweep` object whose keys are JSON Pointers to existing configuration fields and whose values are arrays of scalar overrides. Machine-readable JSON Schemas for the input manifest and result report are in [`docs/schemas/`](schemas/). The default worker count is 2; the current limit is 4 workers and 16 tasks. Results retain manifest order even when tasks finish in a different order. Each task has its own status, timings, result SHA-256 and native-preserving engine result. A failed task does not delete successful task outputs; the report status becomes `partial_failure` or `failed`, and the CLI returns exit code 1 after writing the report.

Sweep expansion produces stable task IDs (`<task-id>-0001`, etc.) and records each point's applied overrides. The current task cap of 16 applies after expansion. Schema v1 tasks remain independent and do not consume one another's results. QALC schedules them with bounded thread-pool execution, while Furqan runs wait for the shared process-wide execution slot used by direct engine calls. Dependencies and explicit typed-artifact inputs are provided by the separate research-workflow DAG below. Neither interface provides checkpoint/resume, a durable job queue or a distributed HPC scheduler.

This is experimental QALC 3.0 development on `qalc-3.0.0/unified-engines`, not a released feature. See the [product vision and technical roadmap](QALC_3.0_RESEARCH_PLATFORM_ROADMAP.md) and [architecture/release gates](QALC_3.0_SUPERATOM_INTEGRATION.md).

## Dependency-aware research workflows (QALC 3.0 development)

Run the first version of the workflow DAG:

```bash
qalc workflow run \
  --config examples/periodic_chain_dag_workflow.json \
  --output outputs/periodic-chain-dag.json
```

The manifest contains:
- An engine task that runs QALC Core's periodic-chain model.
- A dependent analysis task that requests the producer's `qalc.hamiltonian.matrix` artifact and runs `diagonalize_hermitian`.

The scheduler validates task identifiers, dependency references and cycles before executing any engine. Independent ready tasks may run within the configured worker limit; Furqan tasks wait for the shared process-wide execution slot, rather than competing with direct calls or other workflow runs. A dependent task is launched only after every dependency succeeds. Output task records remain in manifest order and include producer/consumer references, SHA-256 identities and numerical residual checks. Successful Furqan engine tasks publish a terminal scalar diagnostics artifact; it is not a spatial field snapshot or certification. A downstream task is marked skipped when a dependency fails. Artifact extraction skips and errors are included in the overall workflow status.

Workflow v1 deliberately supports only the Hermitian diagonalization analysis node consuming an explicitly orthonormal QALC Core periodic-chain Hamiltonian. It rejects unsupported artifact types, generalized eigenproblems and implicit unit/basis conversions. Engine tasks may publish supported artifacts; non-periodic QALC Core geometries do not publish guessed Hamiltonian mappings. This DAG contract is separate from `qalc.experiment` v1, whose tasks remain independent.

The local API exposes the same runner as `POST /workflows/run`. Machine-readable contracts are in `docs/schemas/qalc-workflow-v1.schema.json` and `docs/schemas/qalc-workflow-run-result-v1.schema.json`.

## Portable local research projects (QALC 3.0 development)

Create a project directory and run an experiment directly into it:

```bash
qalc project init --root research/my-project --id my-project --title "My computational physics study"
qalc project run --root research/my-project --config examples/multi_engine_experiment.json
qalc project list --root research/my-project
qalc project verify --root research/my-project
```

`project run` executes the same versioned `qalc.experiment` manifest as `qalc experiment run`, preserves the complete `qalc.experiment-run-result` under `experiments/<experiment-id>/result.json`, writes an ingestion report beside it, and stores explicitly supported artifacts in the project's content-addressed `artifacts/` store. The source experiment result remains the authoritative execution record; artifact ingestion is a separate, auditable post-run step performed automatically by the project command.

Save a dependency-aware DAG run in the same project workspace:

```bash
qalc project run-workflow \
  --root research/my-project \
  --config examples/periodic_chain_dag_workflow.json
qalc project list-workflows --root research/my-project
```

To import a workflow result that was already produced elsewhere:

```bash
qalc project add-workflow \
  --root research/my-project \
  --input outputs/periodic-chain-dag.json
```

The project preserves the full `qalc.workflow-run-result`, validates its input-manifest and engine-result fingerprints, stores every typed output artifact, and records each artifact's task, type and SHA-256 in the project manifest. It also checks that a successful analysis node consumed the exact artifact published by its declared dependency. `project verify` rechecks those producer/consumer links and the artifacts in the content-addressed store. Older v1 project manifests without a workflow index remain readable; newly created projects include a `workflows/` directory and optional workflow index.

To add a saved result instead of running it again:

```bash
qalc project add-experiment --root research/my-project --input results/joint-study.json
```

The project manifest `qalc-project.json` records the experiment IDs, result/report hashes, input manifest fingerprints and artifact references. `project verify` checks these links and calls the underlying artifact-store verifier. It returns exit code 1 if corruption or unindexed files require attention. The project manifest contract is versioned as `qalc.research-project` v1 in `docs/schemas/qalc-research-project-v1.schema.json`.

The current workspace is local. Mutating operations and integrity scans use an in-process thread lock plus a cooperative OS-level file lock for local processes. These are advisory locks for cooperating processes on supported local filesystems, not database transactions, distributed locks or protection against hostile writers. Crash recovery, remote backup, collaboration and cluster scheduling remain outside this workspace contract.

## Scope

The CLI exposes the three models supported by the current `/simulate` service. It does not make QALC an ab-initio DFT/Hartree–Fock package, and it does not expose every research-stage driver as a stable command. The research sweep scripts remain documented separately so their parameters and output contracts can mature before they are promoted to a public CLI.

## Import external Hamiltonians

QALC can import one Wannier90 HR or combined TB Bloch matrix, a PythTB model matrix, a finalized Kwant finite-system matrix, or a dense matrix stored in a NumPy `.npz` file. Every import is checked for matrix structure and Hermiticity before it is saved as a portable `.qalc` bundle.

### Wannier90

```bash
qalc import --provider wannier90 --input silicon_hr.dat --k-point 0,0,0 --output silicon-Gamma.qalc
```

The k-point is in reduced reciprocal coordinates. One `seedname_hr.dat` file supplies the Hamiltonian and the requested k-point selects the single Bloch matrix saved in the bundle. For Wannier90 runs using Wigner-Seitz distance interpolation, pass the matching `seedname_wsvec.dat` with `--wsvec`:

```bash
qalc import --provider wannier90 --input lco_hr.dat --wsvec lco_wsvec.dat --k-point 0.25,-0.25,0.25 --output outputs/lco-k.qalc
```

When `write_ndegen_applied=.true.` appears, QALC records that Wannier90 has already applied degeneracy weights and avoids reapplying them. With `use_ws_distance=.true.`, the HR list is expanded; with `use_ws_distance=.false.`, it is not WS-expanded. The parser enforces a default total-translation limit of 1,000,000; use `--max-wsvec-shifts` to raise it deliberately. The file itself is limited to 256 MiB by default; `--max-wsvec-file-bytes` controls this input-size guard.

### Wannier90 combined TB file

Import the combined `seedname_tb.dat` file to retain the unit-cell lattice and all three real-space position-operator components alongside the selected Bloch Hamiltonian:

```bash
qalc import --provider wannier90_tb --input silicon_tb.dat --k-point 0,0,0 --output outputs/silicon-Gamma.qalc
```

For a source calculation with `use_ws_distance=.true.`, provide the matching WSVEC file unless the HR/TB matrices were already written with `write_ndegen_applied=.true.`:

```bash
qalc import --provider wannier90_tb --input model_tb.dat --wsvec model_wsvec.dat --k-point 0.25,-0.25,0.25 --output outputs/model-k.qalc
```

The bundle's `auxiliary_arrays` hold `position_operator_real_space_angstrom` and `position_operator_r_vectors`; lattice vectors are retained in import metadata. The Hamiltonian and position operator remain separate data. WSVEC file/shift limits are controlled by `--max-wsvec-file-bytes` and `--max-wsvec-shifts`.

### PythTB and Kwant

Create a Python factory that returns a PythTB 2.x `TBModel` or a finalized Kwant finite system, then point QALC at the callable:

```bash
qalc import --provider pythtb --factory examples/pythtb_cli_factory.py:build_model --k-point 0.237 --params '{"mass": 0.2}' --output outputs/pythtb-model.qalc
qalc import --provider kwant --factory examples/kwant_cli_factory.py:build_model --output outputs/kwant-system.qalc
```

The PythTB example defines an onsite parameter named `mass`; the command supplies its value. A factory callable takes no arguments. Scalar model parameters for the upstream Hamiltonian adapter can be passed as JSON:

```bash
qalc import --provider pythtb --factory examples/pythtb_cli_factory.py:build_model --k-point 0.237 --params '{"mass": 0.35}' --output model.qalc
```

A factory is ordinary Python code executed in the current Python process. Only point QALC at model files and modules you trust. QALC does not sandbox user code. PythTB and Kwant remain optional dependencies.

### Sparse NPZ and Matrix Market import

Sparse inputs can be loaded without densifying the matrix. SciPy sparse NPZ accepts CSR and CSC storage; Matrix Market accepts square coordinate-format matrices. For a generalized eigenproblem, supply the overlap matrix in a separate file of the same format:

```bash
qalc import --provider matrix --matrix-format scipy_sparse_npz \
  --input H.npz --overlap-input S.npz --output sparse-model.qalc

qalc import --provider matrix --matrix-format matrix_market \
  --input H.mtx --overlap-input S.mtx --output market-model.qalc
```

The sparse NPZ reader validates archive members, dimensions, pointer/index arrays, finite values and expanded-size budget before reconstructing a QALC matrix. Its structural validation is shared with the portable bundle reader; QALC's stored bundle matrix remains canonical CSR. Matrix Market import accepts coordinate format, rejects dense array format, checks the declared square dimensions, file size, coordinate count and CSR pointer-memory estimate before parsing. Both paths preserve complex entries and validate H/S together. The separate overlap file is necessary to retain the generalized problem `H c = E S c`.

The default import file/expanded-size budget is 256 MiB per input; raise `--max-uncompressed-bytes` deliberately when needed. A successful import re-audits Hermiticity and overlap positive-definiteness before the `.qalc` file is saved.

### Generic dense matrix import

Create an `.npz` file containing a dense array named `H` and, optionally, a same-dimension overlap array named `S`:

```bash
python examples/numpy_matrix_cli_quickstart.py
```

The script writes both `external-model.npz` and `model-metadata.json`. Then import them:

```bash
qalc import --provider matrix --input external-model.npz --metadata model-metadata.json --output external-model.qalc
```

The CLI checks the ZIP member list and total expanded array size before NumPy loads the matrices. The default expanded-size limit is 256 MiB; use `--max-uncompressed-bytes` to set a different positive limit deliberately.

The optional metadata file must contain a JSON object. The optional `--params` argument supplies scalar parameter metadata. When `S` is present, the bundle preserves the generalized eigenproblem `H c = E S c`.

### Inspect a saved bundle

```bash
qalc inspect external-model.qalc
qalc inspect external-model.qalc --output inspection.json
```

Inspection reloads the archive, checks its schema and hashes, reconstructs the matrices, and reruns the Hermiticity audit. The JSON report includes dimension, matrix sparsity, overlap presence, validation details, and retained import provenance.

These are matrix-level workflows. They do not infer missing units, reorder bases, reconstruct source hopping models, or compute band topology automatically. See [external integrations](EXTERNAL_INTEGRATIONS.md) and [portable bundles](MODEL_BUNDLE.md) for provider-specific boundaries.


## Command reference

Use the built-in help for the exact options available in the installed version:

```bash
qalc --help
qalc import --help
qalc inspect --help
qalc evaluate --help
qalc export --help
```

Import commands always validate the assembled matrix before writing the bundle. A failed import exits with status code 2 and does not report a successful bundle write. Inspection applies the same archive, checksum, matrix-shape and Hermiticity checks used by the Python bundle loader.

### Python quickstart with WSVEC

The Python example accepts the same optional paired WSVEC file:

```bash
python examples/wannier90_import_quickstart.py lco_hr.dat 0.25 -0.25 0.25 --wsvec lco_wsvec.dat
```
## QALC 3.0 multi-engine experiments and artifacts (development preview)

The integration branch adds a shared engine registry and a bounded multi-engine experiment runner. These features are experimental and are not part of the QALC 2.0.0 release candidate.

Run the joint example:

    python -m pip install -e ".[superatom]"
    qalc engines --json
    qalc experiment run --config examples/multi_engine_experiment.json --output outputs/joint-study.json

The manifest may launch independent QALC Core and Superatom tasks, including deterministic Cartesian parameter sweeps. Task outputs retain native schemas and are collected in one experiment report. The runner does not imply physical coupling or task-to-task dataflow.

Validate a typed scientific artifact and calculate its stable fingerprint:

    qalc artifact validate --input artifacts/radial-state-study.json
    qalc artifact validate --input artifacts/radial-state-study.json --normalized-output artifacts/radial-state-study.normalized.json

Extract a radial eigensystem from a saved Superatom engine result:

    qalc artifact extract-superatom-radial \
      --input outputs/superatom-engine-run.json \
      --calculation-id radial-state-study \
      --output artifacts/radial-state-study.json

The extractor only accepts a completed native fd_eigensystem calculation. It preserves the radial basis ordering, units, normalization convention, outer boundary label, model/sector information, source configuration hash and a fingerprint of the complete engine-run result. It does not turn radial spinors into a generic Hamiltonian.

See the research-platform roadmap (QALC_3.0_RESEARCH_PLATFORM_ROADMAP.md) and the scientific artifact contract (SCIENTIFIC_ARTIFACTS.md) for the current capabilities and limits.
A completed QALC Core run can also produce a scoped validation artifact:

    qalc artifact extract-qalc-core-validation \
      --input outputs/qalc-core-engine-run.json \
      --output artifacts/core-validation.json

This reports successful propagation and configured numerical-sentinel completion only. It does not certify physical correctness or convergence.
### QALC Core periodic-chain state and spectral artifacts

A completed periodic-chain run can be extracted into a wavefunction artifact and a Hamiltonian artifact:

```bash
qalc artifact extract-qalc-core-wavefunction \
  --input outputs/qalc-core-engine-run.json \
  --output artifacts/final-wavefunction.json

qalc artifact extract-qalc-core-hamiltonian \
  --input outputs/qalc-core-engine-run.json \
  --output artifacts/periodic-chain-H.json
```

The wavefunction extractor copies the native final-state amplitudes and associated scalar diagnostics without renormalization. The Hamiltonian extractor reconstructs the matrix using QALC Core's periodic-chain model builder and the SHA-256-verified normalized input embedded in the engine result. It does not claim the matrix was serialized in the native report.

Diagonalize the validated Hermitian matrix:

```bash
qalc artifact diagonalize \
  --input artifacts/periodic-chain-H.json \
  --spectrum-output artifacts/periodic-chain-spectrum.json \
  --eigensystem-output artifacts/periodic-chain-eigenpairs.json
```

The diagonalizer uses `numpy.linalg.eigh`, stores spectrum and state-major eigenvectors as separate typed artifacts, and records eigenpair/orthogonality residuals. It accepts only an ordinary Hermitian Hamiltonian in an explicitly orthonormal basis; overlap matrices and generalized eigenproblems are rejected. V1 supports only the `periodic_chain` basis for these QALC Core extractors. Mackay-cluster and projected-surface basis maps remain future work.

The same operations are exposed through `POST /artifacts/extract/qalc-core-wavefunction-state`, `POST /artifacts/extract/qalc-core-hamiltonian`, and `POST /artifacts/analyze/diagonalize`.

## Local scientific artifact store (QALC 3.0 development preview)

Artifacts can be stored by canonical SHA-256 in a local directory:

    qalc artifact put --store research-project/artifacts --input artifacts/spectrum.json
    qalc artifact list --store research-project/artifacts
    qalc artifact get --store research-project/artifacts --sha256 <sha256> --output restored-spectrum.json
    qalc artifact verify --store research-project/artifacts

The store contains a `store.json` metadata index and canonical JSON objects in `objects/`. The `get` command revalidates the object hash and index metadata. `verify` exits nonzero for corrupted/missing indexed objects or orphaned files. Repeated puts of identical normalized artifacts deduplicate to the same hash.

Version 1 is local and serializes cooperating threads and local processes with an in-process lock plus an advisory OS-level file lock. This is not a database transaction, distributed lock, network-filesystem guarantee or hostile-writer security boundary. Remote sync, encryption, access-control, backup management and binary sidecars are not provided.

## Ingest artifacts from a finished experiment

After a joint experiment completes, verify the result and add the currently supported typed artifacts to a local content-addressed store:

    qalc experiment ingest-artifacts \
      --input outputs/joint-study.json \
      --store research-project/artifacts \
      --output outputs/joint-study-ingestion.json

The command verifies the preserved experiment input manifest and each successful engine-result hash before extraction. For QALC Core periodic-chain tasks it creates validation, final-wavefunction, reconstructed-Hamiltonian, spectrum and eigensystem artifacts. Other QALC Core models receive the scoped validation artifact plus an explicit unsupported-basis skip. Successful Furqan tasks emit a `furqan.pde-run-diagnostics` artifact with scalar field summaries, residual metadata and up to 50 stability-log entries; it does not contain full spatial fields or certify PDE correctness. Superatom radial-eigensystem artifacts are created for supported completed calculations. Unsupported calculation types are listed as skips; task-level errors do not erase artifacts already stored from other tasks. Repeating ingestion is safe for identical artifacts because the store deduplicates by content hash.

The output is a `qalc.experiment-artifact-ingestion` v1 report. A partial report returns a nonzero exit code so scripts can distinguish complete ingestion from skipped or failed items.
