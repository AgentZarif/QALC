# Furqan PDE engine

QALC includes Furqan as a first-party engine under the shared engine registry.
The vendored implementation lives in qalc_engines/furqan; the adapter is
qalc_engines/furqan_adapter.py. The original standalone FastAPI application is
not included. QALC owns the CLI, API, result envelope, experiment scheduler,
and provenance record.

## Numerical methods

The current Navier–Stokes solver models two-dimensional incompressible flow on
a periodic rectangular domain. It uses Fourier pseudo-spectral differentiation,
componentwise 2/3 de-aliasing, the Fourier Leray projection, and SSPRK(3,3)
time stepping. The Taylor–Green solution is used as a benchmark. The exact
benchmark does not establish accuracy for arbitrary initial data or regimes.

The Gray–Scott solver evolves the documented two-species reaction–diffusion
system on a periodic domain. It uses a five-point spatial Laplacian and
explicit Euler time stepping with a state-dependent positivity bound and
source/sink accounting.

## CLI

Run the Navier–Stokes benchmark:

~~~bash
qalc engine info furqan --json
qalc engine run furqan --config examples/furqan_navier_stokes.json --output results/furqan-ns.json
~~~

Run Gray–Scott:

~~~bash
qalc engine run furqan --config examples/furqan_gray_scott.json --output results/furqan-gray-scott.json
~~~

The same engine is available through GET /engines/furqan and
POST /engines/furqan/run on QALC's local API.

## Configuration

A run configuration has these fields:

- solver_name: navier_stokes or reaction_diffusion.
- params: solver-specific physical parameters and grid settings.
- total_time: positive final time, at most 100.
- target_dt: positive requested time step, at most 1; the solver's time-step
  governor can reduce it.
- rel_tol: positive residual tolerance, at most 1; defaults to 1e-4.
- max_steps: integer step budget; defaults to 10,000 and cannot exceed 100,000.

Grid dimensions are integers from 8 through 512, with at most 262,144 cells.
The adapter also caps nx*ny*max_steps at 50,000,000 cell-steps. Physical
parameters must be finite, positive, and within the solver-specific bounds
enforced by the adapter. Unknown fields are rejected. These are defensive
limits for accidental resource use, not a sandbox or a wall-clock timeout.

The example JSON files are the canonical starter configurations. No automatic
unit conversion occurs; all physical conventions remain those of the native
Furqan engine and must be recorded by the researcher.

## Result and provenance

Every run returns the common qalc.engine-run-result v1 envelope. The complete
native Furqan experiment report is preserved under native_result.report.
The wrapper records a SHA-256 fingerprint of the normalized configuration,
the upstream engine commit, and the execution timestamp. A halted native run
is returned as a structured result with completed=false and
execution_status=halted. QALC's multi-engine experiment runner marks that task
as failed while preserving the native report and its result hash.

## Scientific and software limitations

Furqan is research software, not a certified general-purpose PDE solver.
The verifier evaluates numerical residual callbacks supplied by solver
plugins. It retains symbolic expressions as declarations but does not formally
prove that the callbacks implement those expressions. A passing runtime audit
is not a proof of solver correctness, stability, convergence, or agreement
with experiment. Validation applies only to the tested equations, grids,
parameters, initial conditions, and numerical configurations.

Unexpected Python exceptions raised inside the native solver are converted into a sanitized QALC engine error rather than passed through as raw tracebacks. This is error containment, not process isolation.

QALC permits one active Furqan simulation per process. Conflicting direct Furqan requests are rejected as busy rather than multiplying the configured per-run resource budget. Inside QALC-managed experiment and research-DAG workflows, Furqan tasks are serialized by a shared scheduler lock; other engines remain independently schedulable.

The engine runs synchronously in the QALC process. The adapter's grid and
step budgets reduce accidental overuse but do not isolate untrusted code,
enforce a wall-clock deadline, or protect a public network service. Keep the
QALC API bound to localhost unless a separate authenticated, rate-limited,
resource-isolated deployment layer is implemented. Do not expose the research
API directly to untrusted clients.

See qalc_engines/furqan/UPSTREAM.md for source pinning and license provenance.

## Numerical regression coverage

QALC retains the native numerical regression suite in test_furqan_numerics.py,
adapted from the pinned upstream test suite while removing its standalone
FastAPI checks. The retained checks cover:

- Taylor–Green velocity and pressure reference agreement and divergence.
- Gray–Scott integrated balance, discrete-step residual, and non-negativity.
- Blow-up, NaN, stability-ceiling, and step-budget halting behavior.
- Spectral projection, pressure recovery, and energy decay.
- Gray–Scott positivity/time refinement and SSPRK(3,3) temporal refinement.
- The dealiased spectral energy identity for a general divergence-free field.

QALC's separate test_furqan_integration.py validates the common engine
envelope, configuration rejection, work budget, CLI registry, and shared API.
Passing these finite tests validates only the specific checked configurations;
it is not a proof of general PDE stability, convergence, or correctness.

