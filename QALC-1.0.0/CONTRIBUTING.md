# Contributing to QALC

Thank you for considering a contribution. QALC is a research prototype, so correctness, explicit conventions, and reproducibility take priority over feature count.

## Before opening a pull request

1. Open an issue for substantial API, physics-model, or dependency changes.
2. State the Hamiltonian, basis ordering, units, boundary conditions, and symmetry conventions affected by the change.
3. Include an analytic limiting case or independently sourced benchmark where possible.
4. Add deterministic tests, including invalid-input and undefined-result cases.
5. Run `python test_qalc.py` from a clean environment.
6. Do not claim a new invariant, phase, or physical effect without a literature review and independent validation.

## Scientific code review checklist

- Are sign conventions and basis order explicit?
- Are mathematical domain restrictions validated?
- Are undefined or gapless cases preserved as undefined?
- Are random seeds recorded and paired designs respected?
- Are numerical tolerances justified by conditioning and convergence?
- Does documentation distinguish a software regression test from independent physical evidence?

## Style

Use type hints for public APIs, docstrings for mathematical conventions, and focused functions. Avoid adding mandatory dependencies for optional acceleration or plotting features.
