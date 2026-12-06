# QALC 0.9.6 release notes

QALC 0.9.6 adds Stage 16: seed-bootstrap finite-size scaling of the signed Majorana Lyapunov exponent for the disordered 1D Kitaev chain.

- Added a vectorized batched QR implementation for evaluating the Majorana recurrence across a chemical-potential grid. It is regression-tested against the original scalar solver.
- Added nested-prefix disorder ensembles at lengths 128, 256, 512, and 1024.
- Added seed-bootstrap 95% confidence intervals for ensemble exponents and positive-chemical-potential zero crossings.
- Added paired-seed bootstrap resampling across chemical potential, retaining within-seed correlations.
- Added separate statuses for resolved positive crossings, no resolved topological window, and crossings beyond the scanned grid.
- Added selected matched reflection/Pfaffian/transfer spot checks.
- Added CSV/JSON data, validation report, release report, and regression tests.

This is a finite-size computational study. It does not establish a thermodynamic disorder threshold or claim a new physical discovery.
