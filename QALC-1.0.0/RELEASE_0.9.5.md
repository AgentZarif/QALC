# QALC 0.9.5 — independent 1D class-D invariant cross-validation

## Added

- Real-space periodic/antiperiodic Majorana Pfaffian parity-switch diagnostic.
- QR-stabilized signed zero-energy Majorana recurrence Lyapunov diagnostic.
- Stage 15 matched-disorder audit comparing reflection, Pfaffian parity switch, and recurrence index.
- Tests for clean even/odd rings, critical undefined cases, analytic Lyapunov signs, and a matched disordered three-way comparison.

## Mathematical scope

The Pfaffian and recurrence routines require real, nonzero nearest-neighbour pairing. The recurrence formulation is singular at `abs(hopping) == abs(pairing)`; this is a limitation of the recurrence representation, not a physical transition. Stage 15 is a finite-size cross-validation exercise for the one-dimensional spinless Kitaev chain. It does not establish a thermodynamic disordered phase diagram or a two-dimensional bulk-boundary correspondence.

## Validation

See `QALC_0.9.5_RELEASE_REPORT.md` and `QALC_0.9.5_STAGE15_VALIDATION.json` for sample counts, agreement rates, residuals, and limitations.
