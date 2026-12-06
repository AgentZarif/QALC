# QALC 0.9.1 — Statistical reliability audit

## Release objective

The 0.9.1 milestone improves the statistical interpretation of the Stage 10 disordered class-D experiment. It does not add a new physical Hamiltonian or claim a new phase of matter.

## New capabilities

- `qalc_statistics.py` computes Wilson score intervals for binomial proportions.
- It computes reproducible percentile-bootstrap intervals for realization-level means and medians.
- It groups disorder ensembles while keeping Bott `+1`, Bott `-1`, Bott `0`, and undefined outcomes distinct.
- It calculates matched-seed cluster-bootstrap finite-size crossing diagnostics, including the fraction of bootstrap replicates that exhibit a crossing.
- `stage11_statistical_audit.py` reads the preserved Stage 10 CSV and writes JSON, summary/crossing CSVs, and two figures.
- The Stage 10 driver now embeds statistical summaries in its JSON result and writes two additional CSV outputs.

## Correction to Stage 10 interpretation

The old Stage 10 summary field was calculated as `sum(Bott == +1) / N`; it was therefore the positive-orientation fraction, not the total nontrivial fraction. The source CSV has one negative Bott result at `L=6, W=4.0`. The 0.9.1 audit counts both nonzero signs as nontrivial and reports the signed breakdown separately. The corrected nontrivial fraction at that point is 3/10 rather than 2/10. No other point in the sampled critical window has a negative Bott result.

## Reproducible Stage 11 sample

The audit reads 120 realization-level rows from the Stage 10 critical-window data. With 4,000 matched-seed bootstrap resamples, the adjacent-size crossing detection fractions in the `W=[3.5,4.0]` bracket are 0.7995 (`L=6` vs `8`), 0.7020 (`L=8` vs `10`), and 0.1565 (`L=10` vs `12`). The last pair has no observed crossing in the original sample. These are finite-size diagnostics only.

The release includes `data/stage11/` JSON/CSV/figure outputs, copies of the two figures in `figures/`, the original Stage 10 raw sample, and an explicit methods/limitations report at `docs/STATISTICAL_AUDIT.md`.

## Validation

- Unified acceptance suite: **210/210 passed**.
- Cleanly extracted source distribution: **210/210 passed**; the Stage 11 audit also reproduced from its included source CSV.
- Cleanly extracted final ZIP: **210/210 passed**; its Stage 11 audit and compact Stage 10 driver both ran.
- Wheel: built from the release tree, installed into an isolated target directory, and tested for QALC API version `0.9.1` and statistical-module imports/calls.
- Stage 10 compact integration: 8/8 parity, twist, and disorder smoke checks completed; statistical summaries for four groups and one adjacent-size pair were emitted.
- Stage 11 full post-processing: 120 input records, 12 finite-ensemble groups, 4,000 matched-seed bootstrap resamples per adjacent-size pair.
- `compileall` passed; full-ZIP internal and external SHA-256 checks passed.

See `TESTED_ENVIRONMENT.md`, `reports/qalc_0.9.1_unified_test_run.log`, and `data/qalc_0.9.1_validation.json` for the recorded run.

## Scope

Wilson intervals quantify finite-binomial sampling uncertainty at the sampled `(L,W)` points. Percentile bootstrap intervals assume independently sampled realizations. Crossing intervals are conditional on observing a crossing in a bootstrap replicate and must be interpreted together with crossing-detection fractions. No thermodynamic critical point, universal disorder threshold, critical exponent, mobility gap, or localization transition is claimed.
