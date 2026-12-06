# QALC 0.9.7

## Stage 17: focused disorder scaling at mu = 0

- Adds a batched explicit 2x2 QR recurrence for many independent disorder profiles.
- Cross-checks the batched exponent calculation against QALC's scalar Majorana recurrence.
- Runs 19,840 transfer samples: 128 seeds, 31 W values, and five nested chain lengths (256–4096 sites).
- Uses 5,000 paired-seed bootstrap resamples at each length to estimate the zero of the ensemble-mean largest Lyapunov exponent.
- Adds disjoint 64-seed bank comparisons and near-critical reflection/Pfaffian/transfer spot checks.
- Preserves no-crossing, out-of-scan, multiple-crossing, and undefined invariant outcomes.
- No thermodynamic critical-disorder or novelty claim is made.

See `QALC_0.9.7_RELEASE_REPORT.md` and `docs/STAGE17_MU_ZERO_COLLAPSE.md`.
