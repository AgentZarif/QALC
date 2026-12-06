# QALC 0.9.8 — Stage 18 release

This release adds matched-variance disorder-distribution tests for the 1D spinless Kitaev chain at zero chemical potential.

Disorder ensembles:
- iid box: uniform on `[-sqrt(3) sigma, +sqrt(3) sigma]`;
- iid Gaussian: normal with variance `sigma^2`;
- stationary Gaussian AR(1): unit-variance stationary process with specified positive lag-one correlation, scaled by `sigma`.

The finite-size ensemble uses nested prefixes, common seed identities across parameter values, seed-bootstrap uncertainty, paired seed-bootstrap model differences, and split-half seed-bank checks. Reflection and Pfaffian invariants are computed on identical profile prefixes at selected near-crossing strengths. Undefined values are retained.

Interpretation is intentionally limited to model-specific finite-size Lyapunov-crossing estimates. Matched theoretical variance does not imply identical finite-realization variance, and no thermodynamic critical point, universality class, or new physical phase is established.
