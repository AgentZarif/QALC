# QALC 3.0.0 release gates

**Release state:** unreleased development branch  
**Scope:** QALC Core, Furqan, and Superatom TI as separate engines  
**Purpose:** define evidence required before calling 3.0.0 a release candidate or stable release.

Passing a test suite is necessary, but not sufficient. A green build does not establish physical validity, numerical convergence in every regime, scientific novelty, or production security.

## 1. Source and package integrity

- [ ] The release commit is identified and immutable; all vendored engines are pinned to reviewed upstream commits.
- [ ] License notices and attribution for QALC, Furqan, and Superatom are present in both the repository and source distribution.
- [ ] The Python package metadata, CLI, API, version file, citation metadata, and release notes agree on the released version.
- [ ] Source distribution and wheel build from a clean checkout.
- [ ] The built source distribution and wheel are installed in isolated environments and pass import, CLI-discovery, and smoke tests.
- [ ] The package-content test confirms every runtime module, schema, example, and required license is included.

Version declarations should be changed to 3.0.0 only at the release cut; the development branch must not pretend to be a published 3.0.0 package.

## 2. Continuous integration and portability

- [ ] Required unit and integration suites pass on Python 3.10, 3.11, 3.12, and 3.13.
- [ ] Supported Linux, Windows, and macOS portability jobs pass.
- [ ] Minimum-supported-dependency tests pass.
- [ ] Package build, wheel/source installation, schema checks, CLI/API checks, and all required engine integration tests pass on the same release commit.
- [ ] Live optional integrations either pass or are explicitly classified as optional/unavailable; skips caused by missing required dependencies are not silently treated as successful coverage.
- [ ] No required job is queued, cancelled, or inconclusive at sign-off.

The release decision must use a single commit SHA. Results from different branch heads cannot be combined into one green result.

## 3. Engine-specific numerical evidence

### QALC Core

- [ ] Hamiltonian and overlap construction is checked against independently assembled small reference cases.
- [ ] Dense and sparse eigensolver paths are cross-checked where both are supported.
- [ ] Hermiticity, overlap conditioning, residuals, normalization, and sentinel behavior are tested, including scale-invariant Hermiticity/eigenpair residuals across very small and large matrix scales.
- [ ] Each supported geometry and basis has explicit scope; unsupported geometries fail closed rather than being mapped by guesswork.

### Furqan

- [ ] Navier–Stokes benchmark behavior is checked against the documented Taylor–Green reference over a declared resolution/time-step study.
- [ ] Gray–Scott runs are reproducible for pinned configurations and preserve solver parameters and native diagnostics.
- [ ] CFL control, residual checks, initial-state checks, halt reporting, and resource limits have regression coverage.
- [ ] Results are described in the native model's units and conventions; QALC does not infer SI units or claim general PDE stability from a smoke test.

### Superatom TI

- [ ] The finite-difference eigensystem is compared with the supported independent/exact calculation paths on documented parameter cases.
- [ ] Grid refinement and residual behavior are reported for representative states and parameter regimes.
- [ ] Scan, contour, stability, and aggregate work budgets reject oversized configurations before native execution.
- [ ] Scientific warnings, basis ordering, normalization, boundaries, and researcher-supplied unit metadata are preserved.

Numerical acceptance reports must state the tested parameter domain, tolerances, discretization, and cases not covered. They must not turn a finite set of benchmarks into a universal correctness claim.

## 4. Workflow, artifacts, and provenance

- [ ] Independent-task experiments and dependency-aware DAG workflows preserve manifest order and correctly report failures, halts, and skipped dependents.
- [ ] Engine-native reports are retained with reproducible input/result fingerprints.
- [ ] Typed artifacts validate their scientific context, dimensions, units, basis, normalization, and provenance; no implicit cross-engine conversion is introduced.
- [ ] Artifact-store and project-workspace verification detect tampering, inconsistent manifests, unsafe paths, and interrupted/incomplete records.
- [ ] Concurrency tests cover thread and process boundaries, including the single-active-Furqan execution policy.
- [ ] Example workflows execute from a clean installation and their outputs can be verified from saved manifests.

## 5. Deployment and operational boundaries

- [ ] The unauthenticated development API remains loopback-only through the supported CLI.
- [ ] Documentation explicitly states that direct ASGI hosting can bypass the CLI bind guard.
- [ ] No public or remote deployment is recommended until authentication, authorization, rate limiting, process isolation, hard execution timeouts, monitoring, and resource quotas are implemented and reviewed.
- [ ] Resource admission limits are documented as bounded-work estimates, not hard memory or wall-clock guarantees.

## 6. Independent review and scientific release record

- [ ] A reviewer other than the primary author inspects the engine boundaries, numerical methods, failure handling, schemas, provenance, packaging, and licensing.
- [ ] Any reviewer findings are resolved or recorded as explicit limitations.
- [ ] A release audit records reproducible commands, dependency versions, CI commit SHA, benchmark inputs/results, numerical tolerances, and known limitations.
- [ ] Changelog, release notes, citation metadata, README, examples, and schemas describe the same released behavior.
- [ ] The final tag is created only after every required gate above is evidenced on the release commit.

## Known development limitations

The current 3.0 development branch is an orchestration layer around distinct engines; it does not physically couple their equations. Typed artifact extraction is available for selected QALC Core, Furqan and Superatom outputs. Furqan's v1 artifact is a scalar diagnostics summary, not a spatial field snapshot. The DAG's analysis operation is deliberately narrow and currently consumes a supported QALC Core Hamiltonian artifact. The current API is a local development interface, not a production remote service. Hard process isolation and hard wall-clock termination are not implemented.

These limitations do not prevent useful local research workflows, but they must remain visible in documentation and must not be marketed as completed capabilities.

## Verification snapshot

As of 23 December 2026, the focused QALC 3 multi-engine integration workflow passed on Python 3.10–3.13 at commit `cf0561e03f8e3fcab95a26a5a8ab76361989a4b3`. The full cross-platform/package/interoperability matrix still requires a complete run on the settled release-candidate head. Independent review and the release audit remain outstanding.

**Decision:** QALC 3.0.0 remains unreleased until the required evidence above is complete.
