# Furqan engine provenance

QALC vendors the numerical engine source from:

- Repository: https://github.com/AgentZarif/ProjectFurqan
- Source branch: fix/furqan-hardening-2026-12-04
- Source commit: 6dbd464675f63a57811630fbf9a7c7caa48ba8b8
- Upstream package version: 1.2.0

The vendored module is the Furqan numerical engine only. Its standalone FastAPI
application is not copied because QALC supplies the shared API, CLI, registry,
and experiment interface.

The selected Navier–Stokes implementation uses Fourier pseudo-spectral
differentiation, componentwise 2/3 de-aliasing, a Fourier Leray projection,
and SSPRK(3,3) time stepping. The Gray–Scott solver uses periodic finite
differences and an explicit positivity-controlled step bound.

QALC adds the adapter-level input schema, resource budget, runtime metadata,
and qalc.engine-run-result wrapper. The numerical implementation remains
separate from QALC Core and Superatom.

The engine is research software. Plugin residual callbacks are evaluated at
runtime but are not formally proved to implement their declared symbolic
expressions. Passing tests do not establish general PDE convergence,
stability, or physical correctness. Consult the Furqan upstream README and
technical report before interpreting numerical output.

The pinned source branch does not contain a root LICENSE file. The MIT
license notice was therefore retained from the ProjectFurqan repository's
default branch at the time this vendor snapshot was prepared. Its copyright
and permission notice is preserved in LICENSE in this directory; review the
upstream repository's license before changing the pinned source.
