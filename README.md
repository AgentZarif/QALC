# QALC — Quantum Ab-initio Lattice Calculator

**Package metadata:** 2.0.0 (release-candidate line)  
**QALC 3.0 development:** unified-engine monorepo, not yet released  
**Maintainer:** Hasanul H. Zarif

QALC is a computational-physics research platform for constructing and
studying finite quantum Hamiltonians and lattice-model systems. Its 3.0
development architecture keeps specialist solvers independent while providing
one engine registry, CLI, API, experiment runner, provenance format, and
research workspace.

## QALC 3.0 engine architecture

- **QALC Core:** finite/model Hamiltonians, tight-binding and BdG workflows.
- **Furqan:** periodic 2D Navier–Stokes and Gray–Scott reaction–diffusion.
- **Superatom TI:** continuum spherical hard-wall topological-insulator models.

These are separate physics engines inside one QALC distribution. Shared
orchestration does not imply physical coupling, common units, automatic
conversion, or interchangeable numerical assumptions.

The active integration work is on qalc-3.0.0/unified-engines. QALC 3.0.0 is
not a release declaration; the package metadata remains 2.0.0 until release
gates pass.

## Try the engine registry

From the QALC-1.0.0 project directory:

~~~bash
python -m pip install -e ".[superatom]"
qalc engines --json
qalc engine info furqan --json
qalc engine run furqan --config examples/furqan_navier_stokes.json --output results/furqan-ns.json
qalc experiment run --config examples/multi_engine_experiment.json --output results/joint-study.json
~~~

See [the QALC package README](QALC-1.0.0/README.md), [Furqan engine scope,
safety limits and usage](QALC-1.0.0/docs/FURQAN_ENGINE.md), [the QALC 3
Furqan integration record](QALC-1.0.0/docs/QALC_3.0_FURQAN_INTEGRATION.md),
[the research-platform roadmap](QALC-1.0.0/docs/QALC_3.0_RESEARCH_PLATFORM_ROADMAP.md),
[hardening and validation record](QALC-1.0.0/docs/QALC_3.0_HARDENING.md),
[Superatom integration](QALC-1.0.0/docs/QALC_3.0_SUPERATOM_INTEGRATION.md),
[validation summary](QALC-1.0.0/docs/VALIDATION.md), and
[scientific scope](QALC-1.0.0/docs/SCIENTIFIC_SCOPE.md).

## Scientific claims and safety

QALC is research software, not a certified ab-initio electronic-structure
package or a universally validated physics solver. The Furqan residual
verifier evaluates plugin-provided numerical callbacks; it does not formally
prove that those callbacks implement their declared symbolic expressions.
Tests and runtime sentinels support only their documented configurations and
do not certify general stability, convergence, or experimental agreement.

Furqan's QALC adapter rejects unknown fields and non-finite values and imposes
grid/step budgets. Those limits are guardrails, not process isolation,
authentication, or a wall-clock timeout. Keep the local API bound to localhost
unless a separate secure deployment layer is implemented.

## Release and licensing

The QALC source directory retains its historical name QALC-1.0.0; the current
package metadata and VERSION file, not that directory name, define the
package version. The main branch and prior release history are preserved
while QALC 3.0 is developed on a separate branch.

QALC source and authored documentation are licensed under MIT; see
[LICENSE](LICENSE) and the project's third-party notices. Vendored components
retain their attribution and applicable license notices in their respective
directories.
