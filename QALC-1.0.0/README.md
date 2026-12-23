# QALC — Quantum Ab-Initio Lattice Calculator

**Release candidate · version 2.0.0 · Python 3.10+**

QALC is a modular computational-physics prototype for finite quantum Hamiltonians. It provides a symbolic-law verifier, numerical sentinels, sparse tight-binding Hamiltonian builders, Cayley time propagation, selected real-space topological diagnostics, idealized Mackay icosahedral cluster models, a curved-surface spin-texture model, reproducible research sweeps, and a small local FastAPI service.

> **Important scope statement:** Despite the project's historical name, this release is **not an ab-initio electronic-structure package**. It does not implement self-consistent density-functional theory (DFT), Hartree–Fock, atomic pseudopotentials, structural relaxation, or a materials database. The current Hamiltonians are analytic/model tight-binding constructions. The distribution also contains experimental fixed-sector spin-1/2 XXZ-chain exact diagonalization and a narrowly scoped optional Quimb DMRG2 bridge for even, open, zero-field isotropic antiferromagnetic chains. These preview modules are not a general Hubbard, MPS, or PEPS solver. See [many-body scope](docs/MANY_BODY_SCOPE.md) and [Scientific scope](docs/SCIENTIFIC_SCOPE.md) before interpreting results.
> **BdG scope:** The BdG layer supports a documented particle-first Nambu convention, spinless Kitaev-chain benchmarks, and basis-aware static spin-singlet/spin-triplet pairing matrices. It is not a self-consistent superconducting or interacting many-body solver; pairing amplitudes are supplied by the user.


## Release status

QALC **1.0.0** was the first stable versioned release of this research prototype; it is not the current package version. The current package metadata is 2.0.0 on the release-candidate line. The 1.0.0 release audit records its mathematical scope, independent numerical reproduction, statistical caveats, software validation, and literature/novelty boundaries in [the historical release audit](docs/RELEASE_AUDIT_1.0.0.md). The Stage 20 technical note is in [`paper/`](paper/stage20_kitaev_anderson_reproducibility_note.md), and an independent audit script is in [`audit/`](audit/independent_stage20_audit.py).

The Kitaev–Anderson transfer-matrix mapping and generic weak-disorder Born coefficient are established prior results. QALC makes no claim to have discovered them.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue) ![Version](https://img.shields.io/badge/version-2.0.0--rc-blue) ![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Interoperability status

QALC 2.0.0 remains a release candidate focused on external-model interoperability; it is not a self-consistent DFT or Hartree–Fock package. The `qalc-3.0.0/unified-engines` branch develops QALC 3.0 as a single monorepo and distribution containing QALC Core, Furqan, and Superatom TI as separate first-party engines. This 3.0.0 work is experimental and is not part of the 2.0.0 release candidate.

## QALC 3.0 multi-engine preview

QALC 3.0 development introduces a first-party engine registry. The original finite/model-Hamiltonian workflows remain available as QALC Core; Furqan supplies periodic Navier–Stokes and Gray–Scott solvers through the `furqan` engine; the maintained Superatom continuum spherical hard-wall TI solver remains a separate `superatom-ti` engine. QALC orchestrates these models but does not combine their physics.

On the integration branch, install the optional solver dependencies and discover the engines:

```bash
python -m pip install -e ".[superatom]"
qalc engines --json
qalc engine info furqan --json
qalc engine info superatom-ti --json
```

Run either engine through the same command surface. QALC Core accepts the existing `POST /simulate` request shape:

```bash
qalc engine run qalc-core --config examples/periodic_chain_request.json --output results/core-study.json
qalc engine run furqan --config examples/furqan_navier_stokes.json --output results/furqan-ns.json
qalc engine run superatom-ti --config examples/superatom_ti_study.json --output results/superatom-study.json
```

All three engines produce the same versioned QALC result envelope while preserving their distinct native result schemas. The Furqan adapter records a normalized configuration fingerprint and preserves the native PDE report; the Superatom report retains its configuration fingerprint, units, radial basis ordering, discretization metadata and numerical warnings. The existing `.qalc` format remains for Hamiltonian/overlap model bundles; Superatom run reports are not misrepresented as generic QALC Hamiltonians. No automatic unit conversion is performed.

The same registry and dispatch are exposed by QALC’s local API as `GET /engines`, `GET /engines/{id}`, and `POST /engines/{id}/run`. Experiment manifests and result contracts are versioned in [`docs/schemas/`](docs/schemas/). The vendored implementation is pinned to [Superatom upstream commit 932e743](https://github.com/AgentZarif/superatom-paper-research/commit/932e7433a593336c39f877d2f19c5cc9b5536728) and keeps its own MIT notice. Its standalone repository and `superatom-ti` / `spherical-ti` commands remain separate and usable. The historical spherical-jellium/SOC archive is not included in the maintained engine.

Run QALC Core, Furqan, and Superatom within one experiment using `qalc experiment run --config examples/multi_engine_experiment.json --output results/joint-study.json`. The manifest uses bounded concurrency and preserves each native report. Furqan tasks wait on the shared process-wide execution slot; other engines remain concurrently schedulable. It does not claim physical coupling between unlike models. Furqan's native report remains preserved; successful runs can also be ingested as a typed `furqan.pde-run-diagnostics` summary artifact. This artifact contains scalar summaries and stability diagnostics, not spatial field arrays or certified PDE solutions. See the [QALC 3.0 product vision and technical roadmap](docs/QALC_3.0_RESEARCH_PLATFORM_ROADMAP.md), [Furqan integration and safety record](docs/QALC_3.0_FURQAN_INTEGRATION.md), [Furqan engine guide](docs/FURQAN_ENGINE.md), and [Superatom integration contract](docs/QALC_3.0_SUPERATOM_INTEGRATION.md). This is a development preview, not a 3.0.0 release. The measurable exit criteria are documented in [QALC 3.0.0 release gates](docs/QALC_3.0_RELEASE_GATES.md).

### Typed scientific artifacts (3.0-C development)

The integration branch also introduces a first typed-artifact API:

```python
import hashlib
import json
from qalc_engines import create_artifact, artifact_sha256

source_config = {"example": "replace with the actual run configuration"}
source_digest = hashlib.sha256(
    json.dumps(source_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()

artifact = create_artifact(
    artifact_id="spectrum-check-01",
    artifact_type="qalc.spectrum",
    producer={"engine_id": "qalc-core", "engine_version": "2.0.0"},
    scientific_context={"units": {"energy": "eV"}},
    payload={"energy_values": [-0.2, 0.0, 0.2]},
    provenance={"source_config_sha256": source_digest},
)
print(artifact_sha256(artifact))
```

The v1 registry covers matrices, discrete eigensystems, spectra, observable series, QALC Core wavefunction states, Superatom radial eigensystems, Furqan PDE run diagnostics and validation reports. Inspect a saved artifact with `qalc artifact validate --input artifact.json`; automation can use `POST /artifacts/validate`. Explicit extractors cover all three engines: `extract_furqan_pde_run_diagnostics(...)` preserves scalar PDE summaries and native stability diagnostics (not spatial fields or certification); `extract_superatom_radial_eigensystem(...)` preserves Superatom radial states; and `extract_qalc_core_validation_report(...)` records QALC Core propagation, sentinel non-halt and symbolic-law checks without claiming physical validation. Additional periodic-chain QALC Core operations copy the final wavefunction, reconstruct the Hamiltonian from the input whose SHA-256 is verified, and use `diagonalize_hermitian_hamiltonian_artifact(...)` to emit a spectrum and eigensystem with numerical residuals. These operations reject overlap/generalized eigenproblems and do not yet support the Mackay-cluster or projected-surface basis maps. The QALC Core and Superatom extractors have CLI/API entry points; the Furqan diagnostics artifact is emitted by experiment ingestion and research-DAG extraction. These contracts are documented in [the artifact contract](docs/SCIENTIFIC_ARTIFACTS.md) and its [machine-readable JSON Schema](docs/schemas/qalc-scientific-artifact-v1.schema.json). The branch also adds a local content-addressed store: `qalc artifact put/get/list/verify` and the `ArtifactStore` Python API persist validated records by SHA-256 and verify them on retrieval. The `qalc experiment ingest-artifacts` command verifies a saved multi-engine result and deposits currently supported QALC Core, Furqan diagnostics-summary and Superatom radial artifacts into that store, with an auditable ingestion report. Store v1 serializes cooperating local-process writers with advisory OS-level locks and keeps arrays in JSON; it is not a database transaction or distributed lock. General cross-engine converters, binary sidecars and arbitrary task-to-task artifact dataflow are not implemented; the supported QALC Core Hamiltonian-to-diagonalization DAG is a deliberately narrow exception.

### Local research project workspace (3.0-F development)

The branch adds a portable local workspace that keeps the original experiment result, an auditable ingestion report, and a content-addressed artifact store together. It is local-first and does not require an account or hosted service.

```bash
# Create a project directory.
qalc project init --root research/my-project --id my-project --title "My computational physics study"

# Run a joint-engine experiment and save its result plus supported artifacts.
qalc project run --root research/my-project --config examples/multi_engine_experiment.json

# Inspect saved experiments and verify every result, report and artifact hash.
qalc project list --root research/my-project
qalc project verify --root research/my-project

# Run a dependency-aware DAG directly into the same project.
qalc project run-workflow --root research/my-project --config examples/periodic_chain_dag_workflow.json
qalc project list-workflows --root research/my-project
```

Existing experiment result JSON can also be added with `qalc project add-experiment --root ... --input ...`. Dependency-aware workflow runs can be saved with `qalc project run-workflow --root ... --config ...` or imported with `qalc project add-workflow --root ... --input ...`; inspect them with `qalc project list-workflows`. Workflow outputs, including producer and analysis artifacts, are preserved in the same content-addressed store. Project verification checks canonical experiment and workflow results, their SHA-256 references, ingestion reports, workflow task dependencies, exact producer-to-consumer artifact references, the underlying store and unindexed files. The versioned manifest schema accepts older v1 projects without a workflow list. The workspace serializes cooperating local writers with advisory OS-level file locks; it does not provide database-style multi-process transactions, remote synchronization, collaboration permissions, or a graphical interface yet. See [the project and artifact architecture](docs/SCIENTIFIC_ARTIFACTS.md).

### QALC Core scientific-output pipeline (3.0-C development)

The integration branch now supports a tested first pipeline for periodic-chain calculations. It extracts the native final wavefunction, reconstructs the Hamiltonian from the hash-verified run configuration, and diagonalizes that Hamiltonian into spectrum and eigenpair artifacts:

```bash
qalc artifact extract-qalc-core-wavefunction --input outputs/core-run.json --output artifacts/state.json
qalc artifact extract-qalc-core-hamiltonian --input outputs/core-run.json --output artifacts/H.json
qalc artifact diagonalize --input artifacts/H.json --spectrum-output artifacts/spectrum.json --eigensystem-output artifacts/eigenpairs.json
```

The diagonalization path checks the eigenpair and orthogonality residuals and rejects overlap matrices/generalized eigenproblems. These extractors intentionally support `periodic_chain` only until the cluster and projected-surface basis orderings are fully documented and tested. Experiment ingestion stores all five supported QALC Core artifacts (validation report, final state, Hamiltonian, spectrum and eigensystem), Furqan PDE diagnostics summaries, and Superatom radial artifacts where available.

### Dependency-aware typed-artifact workflows (QALC 3.0-E development)

A separate `qalc.workflow` v1 manifest supports an initial directed acyclic workflow: an engine task publishes validated artifacts, and a downstream analysis task consumes a declared artifact reference only after its producer succeeds.

```bash
qalc workflow run \
  --config examples/periodic_chain_dag_workflow.json \
  --output outputs/periodic-chain-dag.json
```

The example runs QALC Core, extracts its explicitly reconstructed periodic-chain Hamiltonian, then executes a dependent `diagonalize_hermitian` analysis node to produce spectrum and eigensystem artifacts. Ready tasks execute concurrently within bounded worker limits, except Furqan tasks which wait for the shared process-wide execution slot; dependent tasks are skipped when their prerequisites fail. The workflow result records task dependencies, the source artifact ID/hash, output artifacts, residual checks and manifest provenance.

The first DAG release supports one downstream analysis operation and one declared input type: `qalc.hamiltonian.matrix`. It does not yet support arbitrary engine-to-engine conversion, generalized eigenproblems, chained analysis nodes, checkpoint/resume or distributed scheduling. The original `qalc.experiment` v1 contract remains unchanged for independent experiments. See [the dependency-aware workflow schema](docs/schemas/qalc-workflow-v1.schema.json) and [result schema](docs/schemas/qalc-workflow-run-result-v1.schema.json).

## What is included

- `qalc_core.py`, `symbolic_verifier.py` — immutable state snapshots, solver interface, SymPy residual verification, orchestrator, and fail-fast sentinels.
- `solvers.py` — sparse tight-binding Hamiltonians, position operators, periodic-chain reference, and Cayley propagation.
- `qalc_hamiltonian.py` — composable model-agnostic sparse Hamiltonians, structural validation, generalized eigenproblems, and guarded sparse/dense eigenpair solvers.
- `qalc_integrations.py` — QALC 2.0 external-model adapters for Wannier90 HR/TB/WSVEC, Kwant, PythTB 2.x, and generic H/S matrices; numeric Wannier90/PythTB source snapshots can be reconstructed for supported new-k evaluation.
- `qalc_bundle.py` — portable, checksummed `.qalc` v2 bundles preserving sparse Hamiltonians, optional overlap matrices, typed auxiliary arrays, validation summaries and import provenance; v1 bundles remain readable.
- `examples/pythtb_import_quickstart.py` — create periodic or finite PythTB models and import them through the Python API.
- `examples/wannier90_import_quickstart.py` — import one Wannier90 Bloch Hamiltonian, optionally applying paired WSVEC translations.
- `examples/wannier90_tb_import_quickstart.py` — import a combined Wannier90 TB file, including lattice vectors and position operators.
- `examples/pythtb_cli_factory.py`, `examples/kwant_cli_factory.py` — model factories for the external-import CLI.
- `examples/numpy_matrix_cli_quickstart.py` — create a dense H/S NPZ file for CLI import and inspection.
- `qalc_basis.py` — explicit site-major basis ordering, orbital/spin internal states, and spin-1/2 operators.
- `qalc_bdg.py` — explicit particle-first Nambu basis, generic BdG assembly, spinless Kitaev-chain benchmarks, and basis-aware onsite/bond spin-singlet and bond spin-triplet pairing with particle-hole and time-reversal diagnostics.
- `qalc_superconducting_topology.py` — square-lattice spinless chiral p-wave BdG model, Bloch Chern and finite-torus Bott diagnostics, open-flake BdG local Chern marker, edge-weight analysis, seeded scalar disorder, and periodic boundary twists.
- `qalc_physics.py` — basis-aware electron Zeeman, Rashba and intrinsic SOC terms, and gauge-aware Peierls hopping with line-integral quadrature.
- `qalc_symmetry.py` — finite-matrix time-reversal, particle-hole, and chiral residual checks for explicitly supplied operators.
- `qalc_class_d.py` — Pfaffian parity, boundary-twist spectral scans, finite-size Bott/gap scaling, and near-zero localization proxies for the chiral p-wave class-D benchmark.
- `qalc_statistics.py` — Wilson intervals, realization-level bootstrap uncertainty, signed/nontrivial Bott accounting, and matched-seed finite-size crossing diagnostics.
- `qalc_transfer_matrix.py` — column-block BdG strip construction and QR-stabilized quasi-1D Lyapunov/localization-length calculations.
- `qalc_anderson_perturbation.py` — exact real Kitaev-to-Anderson similarity reduction and generic-energy weak-disorder Born/Thouless predictions for iid and correlated disorder.
- `qalc_modeling.py` — finite graph geometries, rectangular 1D–3D lattices, single-orbital and block onsite/hopping terms, coordinate operators, and graph tight-binding builders.
- `qalc_manybody.py` — unreleased fixed-magnetization spin-1/2 XXZ-chain exact diagonalization, combinatorial sector estimates, and sparse-resource reporting.
- `qalc_tensornetwork.py` — optional Quimb DMRG2 adapter for a narrowly specified isotropic antiferromagnetic spin chain; Quimb is not a core dependency and the adapter is not a generic MPS/DMRG solver.
- `examples/heisenberg_dmrg_compare.py` — reproducible small-system comparison of QALC exact diagonalization and the optional Quimb DMRG backend.
- `topology.py` — occupied projectors, Bott index, local Chern marker routines, spectral localizer, and benchmark models.
- `spinful.py` — Rashba, Kane–Mele, Haldane-type terms, symmetry checks, and spin-Bott diagnostics.
- `clusters.py`, `stage6_sweep.py` — idealized Mackay icosahedra, Peierls-field model, and finite-cluster sweep.
- `surface_topology.py`, `stage6_surface_sweep.py` — outer-surface triangulation and a discrete spinor-line-bundle Chern calculation.
- `qalc_cli.py` — command-line simulation plus `.qalc` import, inspection, H/S matrix export, stored/new-k evaluation, and a QALC 3.0 engine registry/dispatch preview.
- `qalc_engines/` — QALC 3.0 engine registry, native-preserving adapters and bounded concurrent multi-engine experiment runner.
- `examples/multi_engine_experiment.json` — runnable QALC Core + Superatom experiment manifest.
- `main_api.py` — local FastAPI endpoints (`/health`, `/simulate`).
- `stage7_figures.py` — generation of the four consolidated figures.
- `stage11_statistical_audit.py` — auditable Stage 11 post-processing of disorder ensembles, finite-size crossings, uncertainty CSVs/JSON, and figures.
- `stage12_transfer_matrix.py` — reproducible Stage 12 transfer-matrix localization sweeps, CSV/JSON outputs, and figures.
- `examples/transfer_matrix_quickstart.py` — a compact single-strip Lyapunov/localization calculation with a clean finite-width band-gap comparison.
- `test_qalc.py` and the stage-specific test modules — unified acceptance/regression suite, including Stage 9–20 superconducting, class-D, disorder, and Anderson-localization tests.
- `docs/` — stage reports, initial build specification, Stage 8 novelty audit, API and reproducibility notes.
- `data/` — raw sweep CSVs and numerical validation JSON; `figures/` — generated PNG figures.

## Quick start

### 1. Create an environment

Python 3.10 or newer is required. Python 3.11–3.13 is recommended. From the extracted `QALC` directory:

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
qalc models
qalc --help
```

See [the CLI guide](docs/CLI.md) for simulation, external import, `.qalc` inspection, dense/sparse/Matrix Market export, and model evaluation at stored or new reciprocal-space k-points.

The optional DMRG integration requires Python 3.11 or newer and Quimb. Install it with `python -m pip install -e ".[tensornetwork]"`, then run `python -m examples.heisenberg_dmrg_compare --sites 10`. The bridge currently accepts only even open chains with Jxy=Jz>0, zero field, and the balanced Sz=0 sector.

If you do not need editable installation, the source files can be run directly from the project directory after installing `requirements.txt`.

### 2. Run the tests

```bash
python test_qalc.py
```

For more reproducible linear-algebra performance on machines with many logical CPU cores, limit BLAS/OpenMP thread oversubscription:

**PowerShell**

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python test_qalc.py
```

**Linux / macOS**

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_qalc.py
```

The unified acceptance runner executes 447 tests (15 expected skips) across Python 3.10–3.13 and also passes on the declared minimum dependencies. Targeted Windows and macOS jobs each exercise 170 portability tests. The release workflow additionally checks live upstream integrations and isolated source/wheel installations; the versioned 2.0.0 release-candidate run will be recorded in `TESTED_ENVIRONMENT.md` after it passes. The official silicon comparison covers eight Wannier bands at 190 k-points, with maximum absolute energy error 1.4522e-5 eV. See `TESTED_ENVIRONMENT.md` and `docs/ROADMAP_2.0.md` for protocols and limitations. The optional `acceleration` extra installs Numba for the Stage 20 weak-disorder benchmark; the NumPy fallback remains available without it.

### 3. Start the API

```bash
uvicorn main_api:app --host 127.0.0.1 --port 8000
```

Then open:

- Health: <http://127.0.0.1:8000/health>
- Interactive API docs: <http://127.0.0.1:8000/docs>

Example request:

```bash
curl -X POST http://127.0.0.1:8000/simulate \
  -H 'Content-Type: application/json' \
  -d '{"model":"periodic_chain","n_sites":16,"steps":100,"dt":0.05}'
```

See [API reference](docs/API.md) for model choices, parameters, units, and example payloads. The service binds to localhost above; do not expose it publicly without adding authentication, rate limiting, deployment hardening, and resource controls.

### 4. Reproduce figures and sweeps

```bash
python stage7_figures.py
python stage10_class_d_research.py --output-dir outputs/stage10
python stage11_statistical_audit.py --input data/stage10_critical_window_finite_size.csv --output-dir outputs/stage11
python stage12_transfer_matrix.py --output-dir outputs/stage12 --iterations 1500 --burn-in 200
python -m examples.transfer_matrix_quickstart
python stage6_sweep.py --output outputs/mackay --orders 1 2 3 --fields -1 -0.75 -0.5 -0.25 0 0.25 0.5 0.75 1
python stage6_surface_sweep.py --output-dir outputs/surface
```

The scripts write generated data into the specified output directories (the Stage 7 figure script writes its figure/report outputs in the project directory). See [Reproducibility](docs/REPRODUCIBILITY.md).


## Geometry and graph model builders (0.8.1)

`qalc_modeling.py` adds finite `GraphGeometry` objects, 1D–3D rectangular nearest-neighbour lattices, onsite terms, complex oriented hopping amplitudes, and a small `graph_hamiltonian` convenience builder. For example:

```python
from qalc_modeling import chain_geometry, graph_hamiltonian

geometry = chain_geometry(12, spacing=1.0, periodic=False)
model = graph_hamiltonian(geometry, onsite=0.0, hopping=-1.0)
report = model.validate()
eigenpairs = model.eigenpairs(k=4)
```

The graph representation is a finite simple graph: parallel edges and self-loops are rejected rather than silently collapsed. Periodic lattice axes require at least three sites because smaller rings need explicit multiple-bond/self-loop conventions. Edge amplitudes follow the stored edge orientation; the conjugate reverse matrix element is inserted automatically. The simple `graph_hamiltonian` helper uses one basis state per site. Version 0.8.2 adds the separate `SiteBasis` and block builder for multiple local internal states, including spin and orbitals. Version 0.8.3 adds explicit Zeeman, Rashba, intrinsic SOC and Peierls terms; fermionic interacting model construction remains a future milestone; the separate unreleased qalc_manybody.py preview currently covers spin-chain exact diagonalization only. See [Geometry and model building](docs/GEOMETRY_MODELING.md).

## Two-dimensional chiral p-wave topology (0.8.7)

Version 0.8.7 adds a spinless square-lattice `p_x + i p_y` BdG model. The clean Bloch Chern number is calculated independently by the FHS method and checked against a periodic finite-system Bott index. Open-boundary flakes support a particle/hole-aggregated local Chern marker and subgap boundary-weight diagnostics. Seeded scalar onsite disorder can be included in periodic real-space models.

Reproduce the phase and disorder data with:

```bash
python stage9_superconducting_topology.py --output-dir outputs/stage9
```

See [2D superconducting topology](docs/SUPERCONDUCTING_TOPOLOGY.md) for the pairing convention, phase boundaries, finite-size diagnostics, and interpretation limits. Boundary localization is not a calculation of edge chirality or proof of protected Majorana modes.

## General Hamiltonian interface (0.8.0)

QALC now includes an additive matrix-level interface for composing independent Hamiltonian terms. It supports sparse CSR assembly, Hermiticity audits, and generalized eigenproblems of the form `H c = E S c` for non-orthogonal bases. Sparse eigenpair calculations use `eigsh`; automatic dense fallback is guarded to avoid accidental memory spikes. See [Hamiltonian core](docs/HAMILTONIAN_CORE.md) and run `python examples/general_hamiltonian_quickstart.py` for a small example.

This is an extensible matrix foundation, not yet an all-purpose symbolic model language. Existing stage-specific builders remain supported and unchanged.

## Units and conventions

- Reduced Planck constant: `hbar = 1`.
- Energy: eV.
- Length: lattice units unless a particular model explicitly declares another geometric convention.
- Time: inverse eV under `hbar = 1`.
- No automatic unit conversions are performed.
- `zeeman_term` defaults to a Bohr magneton in eV/T and field components in tesla; its g-factor is dimensionless.
- `rashba_hopping_term` and `intrinsic_soc_term` take coupling strengths in the model energy unit.
- `peierls_hopping_term` defaults to SI charge and ħ; use positions in metres and vector potential in T·m, or explicitly supply consistently rescaled constants.
- User-supplied wavefunctions are not silently normalized. The sentinel checks the supplied norm.
- Invalid or non-finite results must not be interpreted as physical predictions. Undefined invariants are reported as `UNDEFINED` or rejected at the API boundary.

## Scientific status at a glance

| Area | Current status |
|---|---|
| Core, symbolic verifier, sentinels | Implemented; Stage 1 tests pass |
| Composable Hamiltonian core | Implemented in 0.8.0; 18 focused tests including generalized eigenproblems |
| Geometry and graph model builders | Implemented in 0.8.1; graph/lattice and analytic spectrum tests |
| Site/internal basis and block builders | Implemented in 0.8.2; spin/orbital basis, block Hamiltonian, and SU(2) tests |
| Physical operator terms | Implemented in 0.8.3; Zeeman, Rashba, intrinsic SOC, Peierls phases, gauge-covariance and plaquette-flux tests |
| Sparse tight-binding builder | Implemented; periodic-chain spectrum benchmarked |
| Cayley propagation | Implemented; 10,000-step conservation/accuracy tests included |
| 2D topology diagnostics | Implemented and benchmarked on QWZ/Haldane models; signed convention amendment documented |
| Spinful symmetry models | Implemented; Rashba/Kane–Mele/Haldane test cases included |
| 3D Mackay Peierls clusters | Geometry and finite-spectrum/localization sweeps implemented; full 3D occupied-band Chern invariant is **UNDEFINED** in the present construction |
| Outer Mackay surface texture | Discrete spinor-line-bundle Chern number implemented; it is **not** a bulk invariant of the full 3D cluster or a Hall-conductance calculation |
| Radial localization | Quantified; current larger-cluster reference cases do not establish robust topological surface localization |
| Ab-initio materials electronic structure | **Not implemented** |
| Literature novelty | Focused audit included; no first-in-literature claim established |

Read [Scientific scope and limitations](docs/SCIENTIFIC_SCOPE.md) and the complete [Stage 8 novelty audit](docs/STAGE8_NOVELTY_AUDIT.md) before using results in a publication.

## Project documentation

- [API reference](docs/API.md)
- [QALC 2.0.0 interoperability roadmap](docs/ROADMAP_2.0.md)
- [Preliminary QALC 2.0.0 release audit](docs/RELEASE_AUDIT_2.0.0.md)
- [External model integration guide](docs/EXTERNAL_INTEGRATIONS.md)
- [Portable model bundles](docs/MODEL_BUNDLE.md)
- [Hamiltonian core](docs/HAMILTONIAN_CORE.md)
- [Many-body scope and ED benchmark plan](docs/MANY_BODY_SCOPE.md)
- [Geometry and model building](docs/GEOMETRY_MODELING.md)
- [Basis and block Hamiltonians](docs/BASIS_BLOCK_MODELING.md)
- [Physical operator terms](docs/PHYSICAL_OPERATORS.md)
- [Scientific scope and limitations](docs/SCIENTIFIC_SCOPE.md)
- [Reproducibility guide](docs/REPRODUCIBILITY.md)
- [Validation summary](docs/VALIDATION.md)
- [References and attribution](docs/REFERENCES.md)
- [Stage 8 novelty audit](docs/STAGE8_NOVELTY_AUDIT.md)
- [Changelog](CHANGELOG.md)

## License

QALC source code and project documentation in this distribution are released under the MIT License; see [LICENSE](LICENSE). Third-party Python dependencies retain their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Scientific citations are listed in the Stage 8 audit and [References](docs/REFERENCES.md).

## Citation

A `CITATION.cff` file is included. Since this is a research prototype without a DOI or archival repository identifier in this release, cite the software version and access date according to your venue's requirements. Do not cite the novelty audit as proof that the proposed materials-level research gap is unique.

### Symmetry diagnostics (0.8.4)

QALC includes numerical symmetry checks for supplied time-reversal, particle-hole, and chiral operators. See [`docs/SYMMETRY_ENGINE.md`](docs/SYMMETRY_ENGINE.md) for conventions and limitations. The current release tests symmetry relations but does not automatically assign Altland–Zirnbauer classes.


### BdG and Nambu support (0.8.6)

The BdG module implements spinless Kitaev-chain models and basis-aware spinful pairing. For example:

```python
from qalc_bdg import (
    kitaev_chain_bdg, particle_hole_residual,
    majorana_edge_diagnostics,
)

bdg = kitaev_chain_bdg(40, hopping=1.0, chemical_potential=0.3, pairing=0.6)
print("PHS residual:", particle_hole_residual(bdg))
print(majorana_edge_diagnostics(bdg, edge_sites=3))
```

A minimal spinful onsite singlet model:

```python
from scipy import sparse
from qalc_basis import spinful_basis
from qalc_bdg import onsite_spin_singlet_pairing, site_basis_bdg_hamiltonian

basis = spinful_basis(1)  # site-major (up, down)
h = -0.6 * sparse.identity(basis.dimension, format="csr")
delta = onsite_spin_singlet_pairing(basis, amplitude=0.8)
H_bdg = site_basis_bdg_hamiltonian(basis, h, delta)
```

Run the complete two-model example from the project root with `python -m examples.spinful_bdg_quickstart`.

For spinful pairing, use `spinful_basis` from `qalc_basis` and the constructors `onsite_spin_singlet_pairing`, `bond_spin_singlet_pairing`, and `bond_spin_triplet_pairing`. See [BdG foundations](docs/BDG_FOUNDATIONS.md) for the Nambu convention, spin matrices, parity constraints, and limitations. The edge diagnostic measures near-zero eigenvalues and end probability weight; it does not establish protected Majorana physics by itself. Reproduce the checks with `python bdg_validation.py` and `python spinful_bdg_validation.py`.


## Class-D research diagnostics (0.9.0)

Version 0.9.0 adds a pivoted Pfaffian implementation and the four-TRIM class-D Chern-parity cross-check for the two-band chiral p-wave benchmark. Periodic models accept boundary twists on oriented seam hopping and pair bonds, enabling finite-size spectral-sensitivity scans with explicit particle-hole checks. New finite-size and disorder sweeps record Bott indices, positive quasiparticle gaps, and near-zero inverse participation ratios. The latter are localization proxies, not a proof of a mobility gap. See [`docs/CLASS_D_RESEARCH.md`](docs/CLASS_D_RESEARCH.md) and [`RELEASE_0.9.0.md`](RELEASE_0.9.0.md).



## Quasi-1D transfer-matrix localization (0.9.2)

`qalc_transfer_matrix.py` builds a block-tridiagonal strip representation of the chiral `p_x + i p_y` BdG model and estimates its Lyapunov spectrum using slice-by-slice QR stabilization. At zero energy, the smallest positive exponent gives a finite-width quasi-1D localization length `xi_M = 1/gamma_min`; the normalized quantity `xi_M/M` is reported for width comparisons. The Stage 12 sweep uses matched per-seed disorder profiles across width prefixes and disorder-amplitude rescalings. The width-one Kitaev limit is checked against its analytic decay exponent, and the strip blocks are checked against the existing finite 2D Hamiltonian. These calculations are quasi-1D diagnostics, not proof of a 2D thermodynamic mobility gap or critical point. See [`docs/TRANSFER_MATRIX.md`](docs/TRANSFER_MATRIX.md) and [`RELEASE_0.9.2.md`](RELEASE_0.9.2.md).

## Statistical reliability audit (0.9.1)

`qalc_statistics.py` treats Bott +1 and Bott -1 as distinct nontrivial phases and does not silently recode undefined calculations as trivial. Each finite `(L,W)` ensemble receives Wilson score intervals for defined/nontrivial proportions and realization-level percentile-bootstrap intervals for the median minimum positive energy. Adjacent-size curve crossings use a matched-seed cluster bootstrap; the crossing-detection fraction is reported alongside the conditional interval. These are finite-ensemble diagnostics, not thermodynamic critical-point or mobility-gap estimates. See [`docs/STATISTICAL_AUDIT.md`](docs/STATISTICAL_AUDIT.md).


## Two-lead class-D scattering audit (0.9.3)

`qalc_scattering.py` constructs a wide-band two-lead scattering matrix for finite particle-first BdG Hamiltonians. It verifies full scattering unitarity and particle-hole symmetry, transforms the left reflection block to a Majorana basis, and reports a reflection determinant parity only when the reflection block is itself numerically unitary. If finite transmission is appreciable, the parity is explicitly `None`/`UNDEFINED`. This distinction matters for chiral p-wave strips, where chiral edge transport can prevent a unitary single-lead reflection description. Stage 13 retains realization-level outputs and makes no thermodynamic bulk-invariant claim. See `docs/SCATTERING.md`.


## Independent 1D class-D reflection validation (0.9.4)

`kitaev_chain_reflection_diagnostic` applies the same two-terminal Mahaux-Weidenmüller scattering construction to the 1D spinless Kitaev chain. The Majorana reflection determinant is assigned a parity only when the reflection block is unitary and PHS-compatible. In the clean gapped model, QALC checks the result against `|mu| < 2|t|`; at the gap-closing points it reports the criterion as undefined. The Stage 14 audit uses prefix-matched disorder profiles to compare finite-chain reflection data at several lengths with the width-one transfer-matrix Lyapunov spectrum. The clean gapped benchmark matched the analytic parity in all 18 tested comparisons. In the full 108-sample finite-chain ensemble, 62 parities were defined and 46 remained undefined because reflection was not sufficiently unitary. These are finite-size validation results, not a thermodynamic disorder phase diagram. See [`docs/SCATTERING.md`](docs/SCATTERING.md).


## Independent 1D class-D invariant cross-validation (0.9.5)

QALC 0.9.5 adds `qalc_kitaev_invariants.py`, which implements two diagnostics independent of the existing scattering routine. `kitaev_ring_pfaffian_parity_switch` computes the Majorana-basis Pfaffian signs for a real-space Kitaev ring with periodic and antiperiodic boundary conditions; their product detects the finite-ring ground-state fermion-parity switch. `kitaev_majorana_transfer_lyapunov` evolves the zero-energy Majorana recurrence with QR stabilization and uses the sign of its largest Lyapunov exponent as a finite-length topological/trivial candidate. Near-zero exponents and singular Pfaffians are left undefined.

Stage 15 (`stage15_kitaev_threeway_audit.py`) compares both with the open-chain reflection parity on identical disorder-profile prefixes for each length, seed, and disorder amplitude. This separates the three constructions: open two-lead scattering, periodic/antiperiodic ground-state parity, and a zero-energy Majorana recurrence. The Pfaffian and recurrence routines are intentionally restricted to real, nonzero nearest-neighbour pairing. Their agreement on finite samples is a cross-validation result, not a thermodynamic phase diagram or a claim about 2D bulk-boundary correspondence. See [`docs/KITAEV_INVARIANTS.md`](docs/KITAEV_INVARIANTS.md).

## Disorder finite-size scaling and bootstrap critical estimates (0.9.6)

QALC 0.9.6 adds `stage16_disorder_finite_size.py`. It evaluates the signed zero-energy Majorana recurrence on nested prefixes of independent iid-uniform onsite-disorder sequences, then reports seed-bootstrap confidence intervals for the ensemble-mean largest Lyapunov exponent and its positive-chemical-potential zero crossing. Paired-seed bootstrap resampling preserves correlations across chemical potential. Critical estimates are reported separately at each chain length so finite-size drift remains visible.

A selected matched ensemble additionally compares the transfer index with the real-space PBC/APBC Pfaffian parity switch and the open-chain reflection determinant. Undefined diagnostics remain undefined. The study is limited to the real-pairing nearest-neighbour spinless Kitaev chain with iid uniform scalar onsite disorder. Bootstrap intervals measure seed-sampling uncertainty, not systematic error or the thermodynamic limit. See `QALC_0.9.6_RELEASE_REPORT.md` and the Stage 16 CSV/JSON outputs.


## Focused mu=0 disorder scaling (0.9.7)

`stage17_mu_zero_collapse.py` focuses the disordered Kitaev-chain study on the zero-chemical-potential line. It evaluates the signed Majorana recurrence for many independent iid-uniform onsite-disorder profiles, all requested nested length prefixes, and a fine W grid around the Stage 16 crossover region. A batched explicit 2x2 QR routine is tested against the scalar recurrence. Common standardized random profiles across W preserve paired seed structure; bootstrap resampling preserves those correlations. Each length receives its own crossing estimate and conditional interval, with no-window, out-of-scan, and multiple-sign-change outcomes kept distinct. These are finite-size estimates, not a thermodynamic phase boundary. See `docs/STAGE17_MU_ZERO_COLLAPSE.md`.

### QALC 0.9.8 — disorder-distribution robustness

Stage 18 compares the zero-energy Majorana Lyapunov crossing at matched onsite-disorder variance for iid box, iid Gaussian, and stationary Gaussian AR(1) potentials. The control parameter is the onsite standard deviation `sigma`; for box disorder this corresponds to the half-width `W_box = sqrt(3) * sigma`. Seed-bootstrap intervals, paired model comparisons, split-half robustness checks, empirical variance/correlation audits, and finite-ring Pfaffian / open-chain reflection spot checks are included. Results are finite-size model comparisons, not a thermodynamic universality claim.

#### Stage 18 reproducibility

Run `python stage18_disorder_universality.py` to regenerate the matched-variance disorder study. The complete model definitions, numerical method, default grid, and scope limitations are documented in `docs/STAGE18_DISORDER_UNIVERSALITY.md`.


### QALC 0.9.9 — projective Riccati cross-check and disorder ensembles

QALC 0.9.9 adds a pole-safe homogeneous/projective Riccati propagation for the zero-energy Majorana recurrence, with log-amplitude normalization. It is a second numerical propagation strategy for the same recurrence—not a separate physical invariant—and is compared against the existing 2×2 QR calculation.

The Stage 19 driver compares seven unit-variance disorder processes: box iid, Gaussian iid, binary iid, and stationary Gaussian AR(1) processes with lag-one correlations +0.5, +0.8, −0.5, and −0.8. It reports finite-size zero crossings and seed-bootstrap intervals. These are model-specific numerical estimates, not thermodynamic phase boundaries or universality claims.

Run the study with:

```bash
python stage19_riccati_disorder.py
```

The module exposes `kitaev_majorana_riccati_lyapunov` for a single profile and `run_stage19` for the ensemble study.


### QALC 0.10.0 — exact Anderson reduction and weak-disorder validation

QALC 0.10.0 adds an exact similarity transformation from the real zero-energy spinless Kitaev Majorana recurrence to the one-dimensional Anderson equation. The transformed model has effective hopping `J = sqrt(t^2 - Delta^2)` and a clean Majorana Lyapunov offset `log(q)`, where `q = sqrt((|t|-|Delta|)/(|t|+|Delta|))`.

The Stage 20 driver tests the generic-energy weak-disorder prediction `gamma_A = sigma^2 S(2k)/(8 J^2 sin(k)^2) + o(sigma^2)` against direct Anderson projective propagation for box, Gaussian, binary, and correlated Gaussian AR(1) disorder. It fits a finite-window `c2*sigma^2 + c4*sigma^4` model with seed-bootstrap intervals. Exact band-centre, band-edge, and selected low-denominator commensurability cases are excluded. The formula and limitations are documented in `docs/ANDERSON_REDUCTION.md`. This is validation of a known localization result, not a new localization law or a thermodynamic phase-boundary claim.

Run the benchmark with:

```bash
python stage20_anderson_weak_disorder.py --output data/stage20 --length 16384 --seeds 64 --bootstrap 2000
```

For optional Numba acceleration, install `qalc-research-prototype[acceleration]`. Without Numba, the dependency-free NumPy fallback runs the same recurrence.
