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
