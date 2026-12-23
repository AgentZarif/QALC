# QALC 3.0.0 — Furqan engine integration record

**Branch:** qalc-3.0.0/unified-engines  
**Status:** integration work in progress; not a 3.0.0 release

## Architecture decision

QALC is a single repository and distribution with three first-party engines:

1. QALC Core — finite/model Hamiltonians and the existing quantum-lattice
   workflows.
2. Furqan — periodic two-dimensional Navier–Stokes and Gray–Scott
   reaction–diffusion solvers.
3. Superatom TI — the continuum spherical hard-wall topological-insulator
   toolkit.

The engines retain their own physical models, solver implementations,
configurations, conventions, native reports, and validation. QALC contributes
the registry, adapters, common result envelope, experiment orchestration,
typed artifact layer, and local research workspace. This is an orchestration
monorepo, not a single blended solver.

## What this branch adds

- Pins the Furqan source to ProjectFurqan commit
  6dbd464675f63a57811630fbf9a7c7caa48ba8b8.
- Vendors the Fourier pseudo-spectral Navier–Stokes and Gray–Scott solvers
  into qalc_engines/furqan.
- Adds a strict QALC adapter with solver-specific input validation, provenance
  hashing, native-report preservation, and resource bounds.
- Adds a typed `furqan.pde-run-diagnostics` artifact with native scalar summaries
  and stability diagnostics; it is not a spatial field snapshot or PDE certificate.
- Registers furqan in the Python API, CLI, and experiment runner.
- Adds three-engine example and regression coverage.
- Does not copy Furqan's standalone FastAPI app into QALC.
- Does not delete or rewrite the standalone ProjectFurqan repository.

## Safety and scientific gates

- Reject unknown configuration fields, non-finite values, booleans in numeric
  fields, invalid grids, invalid parameters, and over-budget workloads.
- Preserve a native halted report as a failed run; never relabel it successful.
- Permit one active Furqan simulation per process. Direct calls fail fast when the slot is occupied; QALC-managed experiment and research-DAG tasks wait for the same slot, so they serialize against both direct requests and other workflows.
- Make explicit that plugin residual callbacks are not formal proofs.
- Keep API deployment local-only by default in documentation. Adapter limits
  are not a sandbox, authentication layer, or wall-clock timeout.
- Test QALC Core, Furqan, and Superatom both individually and in one
  multi-engine manifest.
- Build source and wheel distributions and check that the vendored package,
  license, provenance, docs, examples and tests are included.

## Release rule

The package's current metadata remains 2.0.0 during this work. QALC 3.0.0
must not be declared released until the complete engine matrix, packaging,
API/CLI, provenance, documentation, and independent numerical regression
gates have passed. The existing main branch and its release history are not
modified by this development branch.
