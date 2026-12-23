# QALC 3.0.0 — unified QALC and Superatom architecture

**Status:** Integration design and engineering branch  
**Target:** QALC 3.0.0  
**Superatom source baseline:** `AgentZarif/superatom-paper-research` commit `932e7433a593336c39f877d2f19c5cc9b5536728` (`superatom-ti-toolkit` 0.14.0)

## 1. Product direction

QALC 3.0 is one computational-physics application with multiple explicitly named physics engines. QALC's existing lattice, finite-Hamiltonian, matrix-interchange and many-body functionality remains one engine family. Superatom's continuum spherical hard-wall topological-insulator solver becomes another first-class engine inside the same application.

The unified product should share the command surface, configuration conventions, result envelopes, provenance, validation policy and packaging. It must not pretend the two physical models are the same Hamiltonian or silently convert their units, basis conventions, boundary conditions or observables.

## 2. What is being integrated

The maintained Superatom product is the installable `superatom-ti-toolkit` package (currently 0.14.0), imported upstream as `superatom_ti`. Its maintained scope is the continuum spherical hard-wall TI model

\[
H(\mathbf{k})=(M-B|\mathbf{k}|^2)\tau_z+
A\tau_x(\boldsymbol{\sigma}\cdot\mathbf{k}),\qquad \hbar=1.
\]

It exposes exact-determinant residuals, non-certified zero-mode and spectral candidate scans, finite-difference spectra and radial eigensystems, convergence/comparison studies, stability diagnostics, contour argument-principle diagnostics, and a configuration-driven multi-calculation workflow.

QALC Core's existing engine centers on finite/model Hamiltonians, external Wannier90/PythTB/Kwant import, H/S matrices, portable model bundles, eigensolvers and selected numerical/topological tools. Furqan contributes a separate PDE engine for periodic Navier–Stokes and Gray–Scott reaction–diffusion. All three engines are registered in the unified application, but the underlying model assumptions remain distinct.

## 3. Unified architecture

### Shared application layer

- One `qalc` executable and Python package.
- An engine registry that reports engine identifiers, versions, model families, supported operations and optional requirements.
- A common configuration dispatch and strict-JSON result envelope, exposed through both the CLI and local HTTP API (`GET /engines`, `GET /engines/{engine_id}`, `POST /engines/{engine_id}/run`).
- Shared provenance, input fingerprints, runtime metadata, output paths and error handling.
- Common documentation and one release/CI process.

### Physics-engine layer

- `qalc-core`: existing QALC finite/model-Hamiltonian and interoperability engine.
- `furqan`: the maintained PDE solver family, exposed through the QALC adapter.
- `superatom-ti`: the maintained Superatom solver, exposed through a QALC adapter.
- Future engines must implement the same adapter contract without weakening their own domain assumptions.

The first integration uses a namespaced vendored copy at `qalc_engines/superatom_ti`, synced from the pinned upstream commit above. It uses a QALC-specific import path to avoid colliding with a separately installed upstream `superatom_ti` package. Only maintained package source is vendored; the historical research archive is not pulled into the QALC runtime or distribution.

### Result and artifact layer

QALC's existing `.qalc` format remains a model-Hamiltonian bundle. It is not repurposed to hold unrelated solver reports.

Superatom calculations initially retain their native `superatom.run-results` report inside a versioned QALC run-result envelope. That preserves native result fields and warnings exactly while adding a common engine identifier, software provenance, input fingerprint and QALC schema version. A separate binary run-artifact format can be considered later for very large radial eigensystems; it is not a prerequisite for a sound first integration.

## 3A. QALC workload guardrails

The QALC adapter first validates the complete upstream v1 input structure, including required/allowed root, study, model, units and calculation fields, unique calculation IDs, operation-specific parameter keys and JSON types. It rejects malformed studies before optional-dependency checks or native imports. It then applies an additional local-work budget before invoking the vendored toolkit. The current policy allows at most 8 calculations per study,
caps adaptive scan grids at 40,000 samples, limits finite-difference grids to
1,500 interior points, constrains angular momentum to j <= 100.5, rejects
non-finite dimensionless model parameters, bounds stability/contour refinement vectors, and
rejects aggregate studies above 8,000,000 estimated work units. The exact
limits are exposed by qalc engine info superatom-ti --json under
runtime.resource_policy.

These are admission-control estimates, not a wall-clock deadline or an OS
sandbox. The native toolkit still validates physical/numerical parameters,
and each output retains its original warnings. The aggregate work score is a
conservative orchestration guard, not a measured runtime prediction.

## 4. Engine adapter contract

The initial adapter should provide:

- `engine_info()`: stable identifier, display name, engine version, model family, operations and scientific-scope warning.
- `run(config)`: accept the existing Superatom schema-version-1 configuration and call the maintained workflow API.
- `wrap_result(native_report)`: preserve the native report and place it in the common QALC result envelope.
- Strict JSON validation: reject NaN/Infinity and unsupported values; do not silently coerce user data.
- Deterministic input fingerprinting: keep Superatom's existing canonical configuration SHA-256 as the authoritative native fingerprint and expose it in the outer envelope.

The adapter must call the public workflow interface. It must not duplicate the solver, call private numerical routines, or reconstruct radial Hamiltonians from eigenvectors.

## 5. CLI and Python interface

Proposed CLI:

```text
qalc engines --json
qalc engine info qalc-core --json
qalc engine info superatom-ti --json
qalc engine run qalc-core --config examples/periodic_chain_request.json --output results/core.qalc-run.json
qalc engine run superatom-ti --config examples/superatom_ti_study.json --output results/superatom.qalc-run.json
```

The original Superatom command `superatom-ti` and its `spherical-ti` compatibility alias remain supported in the standalone repository. The native Python API remains usable upstream. QALC becomes the unified front end, not a forced replacement for the standalone package. QALC Core also supports the common run envelope by validating and dispatching its existing simulation request schema through `main_api.SimulationRequest` and `simulate`.

## 6. Scientific and numerical boundaries

- A Superatom determinant residual or finite-grid candidate is not automatically a certified root or complete spectrum.
- A finite-difference radial eigensystem is a discretized result. Grid convergence remains a separate numerical check.
- The Superatom radial basis ordering, normalization and hard-wall boundary condition must be preserved in outputs.
- Unit strings remain metadata unless an explicit, tested conversion is added. The first integration performs no automatic unit conversion.
- A Superatom result is not silently turned into a generic QALC `Hamiltonian`. Matrix export requires an explicit public Superatom matrix API with documented basis ordering, units and sparse/dense conventions.
- The original spherical-jellium/SOC archive is a separate historical model and is not the maintained Superatom TI engine. It is not silently merged into this product.

## 7. Version and compatibility policy

- QALC 2.0.0 remains the stable baseline while this work proceeds on the dedicated `qalc-3.0.0/unified-engines` branch.
- QALC 3.0.0 is a major release because it adds a second first-class physics engine and a common engine/result layer.
- Vendored source records the exact upstream repository, commit, package version and license. Updates are explicit sync commits, not silent copies.
- The standalone Superatom repository remains independently buildable and tested.
- The QALC 2.0 `.qalc` model-bundle schema remains backward compatible; the new run-result envelope has its own schema version.

## 8. Engineering milestones and release gates

1. **Contract and provenance:** pin the upstream Superatom source and document model/operation boundaries. Done in this design checkpoint.
2. **Vendored engine:** integrate the maintained `superatom_ti` source under a QALC namespace with upstream provenance.
3. **Adapter and registry:** implement discovery, engine info, native workflow dispatch and a strict common result envelope.
4. **Unified CLI:** add `qalc engines` and `qalc engine info/run` without breaking existing `qalc run/import/inspect/evaluate/export` commands.
5. **Parity and regression:** compare QALC-dispatched Superatom results with upstream standalone results for each supported operation; preserve native warnings, basis ordering, units, and normalization.
6. **Packaging and compatibility:** build wheel/sdist; test Python 3.10–3.13; verify declared minimum dependencies; run original QALC and Superatom regression suites.
7. **Release candidate:** complete an independent integration audit, update README/changelog/citation/release notes, and verify the exact versioned 3.0.0 artifacts before tagging.

## 9. Research-platform direction

The integration goal has expanded from a two-engine wrapper into a research environment. The first orchestration primitive is the versioned `qalc.experiment` manifest: it runs multiple independent engine tasks concurrently and records task-level outcomes in one `qalc.experiment-run-result`. See [the QALC 3.0 product vision and technical roadmap](QALC_3.0_RESEARCH_PLATFORM_ROADMAP.md).

The next architecture layer is a typed scientific-artifact contract for matrices, basis descriptors, eigenpairs, spectra, observables, radial eigensystems and validation reports. Only explicit, validated converters may connect engine outputs to downstream inputs. QALC 3.0 must not infer physical coupling merely because two tasks appear in one manifest.

The independent-task experiment runner is bounded, synchronous and in-memory. A separate dependency-aware DAG supports a deliberately narrow set of typed-artifact analysis nodes. Neither runner provides persistent scheduling, checkpoint/resume, caching, remote execution or a generic unit-conversion framework. Furqan tasks are serialized against the shared process-wide execution slot; other engine tasks may still run concurrently.

No QALC 3.0.0 version bump, tag or release should occur until these gates pass.
