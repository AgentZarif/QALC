# QALC 3.0.0 hardening and validation record

**Branch:** qalc-3.0.0/unified-engines  
**Release state:** unreleased; hardening work under review  
**Scope:** local research-software robustness, not a security certification

## Execution-state truthfulness

- One shared status interpreter examines explicit engine-level failure and native-report completed=false signals.
- Both the independent multi-engine experiment runner and the dependency-aware research DAG mark a halted native calculation as failed.
- The original engine envelope is retained with its hash. Failed tasks do not emit typed artifacts or allow downstream dependent analysis to run.
- The research-project writer and verifier validate the failed-task record, paired result/hash fields, engine provenance, and the content hash.

## Numerical workload admission

### QALC Core

- The common engine adapter rejects non-string object keys and Python-only/non-finite values before Pydantic validation.
- Integer fields reject booleans and non-integer values; numeric fields reject booleans and numeric strings rather than coercing them.
- The native `SimulationRequest` applies the field bounds and rejects unknown configuration keys.
- Unexpected native exceptions are converted to `EngineError` with the exception class only; raw internal exception messages are not returned.
- QALC Core remains a finite/model-Hamiltonian engine. These input checks do not establish physical validity or convergence outside the documented benchmark cases.

### Furqan

- Strict JSON configuration, type and finite-value checks.
- Grid dimensions are limited to 512 by 512 and aggregate work is capped at 50,000,000 grid-cell steps per run.
- A process permits one active Furqan run. Direct requests fail fast when it is occupied; QALC-managed experiment and research-DAG tasks wait on the same process-wide slot, serializing against both direct requests and other workflows.
- Unexpected Python exceptions are contained at the engine boundary.
- Native completed=false reports remain halted and cannot be marked successful.
- Successful Furqan runs can emit a provenance-checked scalar diagnostics artifact. It preserves native summaries and stability logs but is not a spatial field snapshot or certification.

### Superatom TI

The adapter mirrors the complete upstream v1 input shape (root/study/model/units/calculation IDs/operation parameter keys and JSON types) before checking optional dependencies or importing the native numerical workflow. It then applies local study-count, grid/sample and aggregate-work limits. The numerical limits are discoverable through qalc engine info superatom-ti --json, under runtime.resource_policy. The upstream toolkit remains authoritative for physics-domain validation.

The policy caps calculation count, adaptive scan samples, finite-difference grid points, stability and contour refinements, angular momentum, and total estimated work. It also rejects non-finite or underflowed dimensionless model parameters. The aggregate work score is an admission-control estimate, not a measured runtime or memory prediction.

The toolkit retains its own domain checks and scientific warnings. An allowed calculation is not thereby certified as converged or physically validated.

## Hamiltonian and artifact validation

- Generalized Hamiltonian solves audit Hermiticity and overlap positivity before solving. Large overlap-matrix positivity is identified as a numerical sparse estimate, not a proof.
- Dense overlap validation rejects non-finite rescaled eigenvalue results.
- Eigensolver selectors are type-checked before membership tests.
- Hermiticity and generalized-eigenpair residuals use scale-normalized calculations; uniform energy/overlap rescaling does not silently relax the relative Hermiticity test.
- The QALC Core engine adapter rejects bool/string numeric coercion and contains unexpected native exceptions without returning raw internal exception text.
- Scientific validation artifacts must have aggregate status consistent with their individual checks: a failed check means failed; indeterminate or not-run checks prevent an overall passed status.
- Artifact input is checked for strict JSON-compatible values, including string-only object keys.

## Project and artifact-store consistency

- Project workspaces and artifact stores use cooperative OS-level writer locks for local processes, in addition to in-process thread locks.
- Artifact writes and store verification share the same lock, preventing a verifier from observing an intermediate object/manifest transaction.
- Project verification checks preserved failed engine-result hashes and the native engine's input fingerprint.
- The locks are advisory and cooperative. They are intended for local filesystems, not network filesystems, and are not protection against a hostile process with write access to the workspace.

## API deployment boundary

The qalc serve CLI refuses non-loopback bind addresses because the development API has no authentication or rate limiting. A user who launches the ASGI app directly with a different server can bypass that CLI guard; remote deployment must add authentication, authorization, rate limiting, resource isolation, and operational monitoring before exposure.

## Validation boundary

A passing unit, integration, interoperability, or package test confirms only the tested software paths and numerical cases. It does not prove general PDE stability, topological correctness across all parameter regimes, physical agreement with experiment, or scientific novelty. QALC 3.0.0 must remain unreleased until the current CI matrix, source/wheel checks, numerical regressions, independent code review, and release audit are complete.
