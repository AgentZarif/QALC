# QALC 0.9.9 — Stage 19

## Added
- `kitaev_majorana_riccati_lyapunov`: pole-safe homogeneous/projective Riccati propagation for the zero-energy Majorana recurrence, with log-amplitude normalization and explicit near-zero classification tolerance.
- `stage19_riccati_disorder.py`: reproducible ensemble comparison of QR and Riccati propagation across seven unit-variance disorder models.
- Binary iid disorder and stationary Gaussian AR(1) processes with both positive and negative lag-one correlations.
- Seed-bootstrap finite-size crossing estimates, disorder-profile audits, pairwise crossing contrasts, and figures.

## Stage 19 run
- 7 disorder models, 48 seeds/model, 61 sigma values, and 5 lengths (128–2048 sites).
- 102,480 transfer samples.
- Maximum absolute QR/Riccati exponent difference: 0.0 at reported floating-point precision.
- The projective Riccati and QR methods use the same recurrence; agreement is a numerical implementation cross-check, not an independent physical invariant.

## Validation
- Full test suite: 271 tests passed.
- Clean ZIP extraction: see release validation report.
- Clean source archive extraction: see release validation report.
- Wheel import and functional smoke test: see release validation report.

Finite-size critical sigma values are model-specific. No thermodynamic phase boundary or universality claim is made.
