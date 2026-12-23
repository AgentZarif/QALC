# Third-party notices

QALC imports the following Python packages at runtime. Their code is **not vendored** in this source distribution; users install them separately through `requirements.txt` or package metadata. Each dependency remains governed by its own license and notices. Check the license text distributed by the exact installed version before redistributing a binary environment.

| Dependency | Project | License commonly distributed upstream |
|---|---|---|
| NumPy | https://numpy.org/ | BSD-style |
| SciPy | https://scipy.org/ | BSD-style |
| SymPy | https://www.sympy.org/ | BSD-style |
| Matplotlib | https://matplotlib.org/ | Matplotlib license (PSF/BSD-compatible terms) |
| FastAPI | https://fastapi.tiangolo.com/ | MIT |
| Pydantic | https://docs.pydantic.dev/ | MIT |
| Uvicorn | https://www.uvicorn.org/ | BSD-style |
| HTTPX | https://www.python-httpx.org/ | BSD-style |

The QALC repository's MIT license applies to the QALC-authored source and documentation in this distribution, not to the dependencies or the cited scientific publications. If you redistribute QALC together with installed dependencies, include the applicable upstream notices.

## Scientific method attribution

The project implements or discusses established methods. Please cite the original methodological publications when using those methods in research. A selected reference list is provided in `docs/REFERENCES.md`; the larger focused literature audit is in `docs/STAGE8_NOVELTY_AUDIT.md`.

## Vendored Superatom TI Toolkit source

QALC 3.0 development vendors the maintained Superatom TI Toolkit numerical package under `qalc_engines/superatom_ti`:

- Upstream: https://github.com/AgentZarif/superatom-paper-research
- Pinned source commit: `932e7433a593336c39f877d2f19c5cc9b5536728`
- Upstream distribution/version: `superatom-ti-toolkit` 0.14.0
- License: MIT; the upstream license text is included at `qalc_engines/superatom_ti/LICENSE` in the source distribution and installed package.

Only the maintained runtime package is vendored. The historical research scripts/data and upstream standalone CLI are not included in QALC's runtime. QALC continues to depend on NumPy and SciPy as separately installed packages; the optional `superatom` extra selects versions meeting the upstream solver's declared minimums.

## Furqan PDE engine

The vendored qalc_engines/furqan/ implementation is maintained in the
AgentZarif/ProjectFurqan repository and is pinned in
qalc_engines/furqan/UPSTREAM.md. Its authored source is distributed under
the MIT License; the original license notice is retained in
qalc_engines/furqan/LICENSE. QALC's adapter and orchestration code are
additional QALC-side integration work. The native numerical methods and
scientific limitations remain those documented by Furqan.
