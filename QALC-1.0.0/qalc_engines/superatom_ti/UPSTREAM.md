# Vendored Superatom TI Toolkit source

- Upstream repository: https://github.com/AgentZarif/superatom-paper-research
- Pinned upstream commit: `932e7433a593336c39f877d2f19c5cc9b5536728`
- Upstream distribution: `superatom-ti-toolkit`
- Upstream version: `0.14.0`
- License: MIT (see adjacent `LICENSE`)

Vendored runtime modules: `__init__.py`, `_exact.py`, `api.py`, and `workflow.py`. The standalone CLI is intentionally not copied; QALC provides the unified command surface. The historical research scripts and data are intentionally excluded.

The vendored package is imported as `qalc_engines.superatom_ti` to avoid collisions with a separately installed upstream `superatom_ti`. Syncs must be explicit, commit-pinned updates accompanied by upstream regression and QALC integration tests. Do not edit vendored numerical routines independently; keep orchestration and cross-engine policy in the QALC adapter layer.
