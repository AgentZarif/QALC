# Tested environment

QALC 0.9.5 release validation was performed in:

- Python 3.13.5
- NumPy 2.3.5
- SciPy 1.17.0
- SymPy 1.14.0
- setuptools 82.0.1

The full unittest suite passed 244/244 tests. Stage 15 ran 72 matched finite-chain samples; all 58 samples where reflection, Pfaffian, and transfer indices were all defined agreed, and all 18 clean analytic comparisons matched. See `QALC_0.9.5_RELEASE_REPORT.md` for the residuals and scope limitations.

This is a tested configuration, not a claim that every supported Python version or dependency combination has been exercised.


## QALC 0.10.0 validation

Stage 20 was run with Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, Matplotlib from the project environment, and optional Numba acceleration. The complete unified `unittest` suite passed 281/281 tests. The NumPy fallback is separately compared with the Numba kernel by a regression test. Package extraction and installation checks are recorded in `QALC_0.10.0_RELEASE_REPORT.md`.


## QALC 1.0.0 release validation

Local validation was performed on Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0, Matplotlib 3.10.8, Numba 0.65.1, and setuptools 82.0.1. The complete stdlib `unittest` runner passed **284/284 tests**; pytest independently reported **284 passed and 53 subtests passed**. The Stage 20 full driver regenerated its raw ensemble, fit table, mapping audit, and Lyapunov summary exactly at serialized precision. The independent audit script reproduced 4,032 selected observations with maximum absolute difference `4.856e-14` and independently recovered the 20/21 Born-coefficient interval-containment result.

The 1.0.0 wheel was built without dependency resolution, installed into an isolated target directory, and its package imports and Stage 20 functions were smoke-tested. GitHub Actions is configured for Python 3.10–3.13; hosted CI has not yet run, so cross-version validation remains pending.


The GitHub Actions workflow defines a Python 3.10–3.13 matrix. Those hosted jobs have not yet run; only the local Python 3.13.5 environment is claimed as tested.

## QALC 2.0 interoperability development validation — 2026-12-07

The QALC 2.0.0 interoperability development branch adds 27 integration and portable-bundle regression tests to the 284-test 1.0.0 baseline (311 tests total). GitHub Actions run [47756101309](https://github.com/AgentZarif/QALC/actions/runs/47756101309) completed successfully on Python 3.10, 3.11, 3.12 and 3.13.

The new tests cover Wannier90 parsing and Bloch-matrix construction from synthetic one- and two-orbital fixtures, Wigner-Seitz degeneracy handling, malformed and incomplete files, non-finite values, allocation limits, generic external H/S matrix import, non-orthogonal generalized eigenproblems, a mocked Kwant sparse-matrix interface, portable bundle round-trips with and without overlap matrices, checksums, unsupported schemas, unexpected archive members, and decompression-size limits. The adapters have not yet been validated against a production Wannier90 export or an installed live Kwant package; those remain explicit 2.0.0 release gates.

## QALC 2.0 external-model integration validation

The dedicated optional-integration CI jobs now exercise both upstream formats against real reference inputs:

- **Kwant 1.5.0:** a real finalized two-site single-orbital chain and a two-site two-orbital chain are imported. The single-orbital matrix and eigenvalues are checked against an independently constructed analytic NumPy reference.
- **Wannier90 silicon tutorial:** the workflow downloads the files at pinned commit \`1ea0739ca792092de14d492fe035a7f251c5f8d6\`, verifies the Git blob IDs for all three source files, parses the 8-Wannier / 93-R-vector Hamiltonian, and compares all eight QALC interpolated bands at all 190 supplied k-points against \`silicon_band.dat\`.

The tutorial data are fetched during CI and are not redistributed in this repository. The tests are optional in the normal dependency-light Python matrix; the dedicated jobs install/fetch their external reference inputs.
