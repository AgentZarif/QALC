# Stage 11 — Statistical reliability audit

QALC 0.9.1 adds a finite-ensemble statistical layer for the class-D disorder experiment. It is a post-processing analysis of realization-level records, not a new Hamiltonian model.

## Outcome definitions

For each `(L, W)` ensemble, the audit separates:

- `Bott = +1`: nontrivial index with positive orientation;
- `Bott = -1`: nontrivial index with negative orientation;
- `Bott = 0`: trivial index;
- undefined Bott calculation: no index assignment.

A realization is called **nontrivial** when its Bott index is defined and nonzero. The signed counts are retained. Undefined samples are excluded from the conditional nontrivial fraction and separately included in the defined-fraction denominator. They are never silently relabelled trivial.

This corrects the Stage 10 table's narrower `Bott = +1` counting rule. The 120-row source file contains one `Bott = -1` realization at `L=6, W=4.0`; its nontrivial fraction is therefore 3/10, not 2/10. The other reported counts in the sampled 12-point window are unchanged.

## Uncertainty methods

### Proportions

The defined fraction, nontrivial fraction, and signed fractions use the two-sided Wilson score interval:

\[
\frac{\hat p+z^2/(2n)\ \pm\ z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}
{1+z^2/n}.
\]

Wilson intervals behave sensibly when the observed fraction is 0 or 1 and are preferable to a symmetric normal approximation for the small ensemble sizes used here.

### Gap summaries

For the minimum positive quasiparticle gap, the reported median and interval are calculated by percentile bootstrap over realization-level samples. The bootstrap resamples disorder realizations with replacement. This treats the supplied seeds as independent samples; it does not handle any unrecorded correlation in seed generation or spatial correlations within a realization.

### Adjacent-size curve crossings

For adjacent sizes, the audit compares the nontrivial fractions at two disorder endpoints and linearly interpolates a crossing when the two size curves exchange order. It then performs a **matched-seed cluster bootstrap**: the same resampled seed indices are used for both sizes and both disorder endpoints.

Three quantities are reported:

1. observed linear crossing, if one exists in the selected bracket;
2. percentile interval of the bootstrap crossing distribution, conditional on a crossing being present;
3. fraction of bootstrap replicates in which a crossing exists, with a Wilson interval.

The conditional crossing interval must not be quoted without the crossing-detection fraction. It is a finite-size diagnostic, not a confidence interval for a thermodynamic critical disorder strength.

## Results from the preserved Stage 10 sample

The source data contain 120 records: `L=6,8,10,12`, `W=3.5,4.0,4.5`, and ten matched seeds at each point. All 120 Bott calculations are defined. Corrected nontrivial fractions are:

| L | W=3.5 | W=4.0 | W=4.5 |
|---:|---:|---:|---:|
| 6 | 0.20 | 0.30 | 0.00 |
| 8 | 0.60 | 0.20 | 0.00 |
| 10 | 0.80 | 0.10 | 0.00 |
| 12 | 1.00 | 0.30 | 0.00 |

With 4,000 bootstrap resamples and the bracket `W in [3.5, 4.0]`:

| Size pair | Observed crossing | Bootstrap crossing detection fraction | Conditional bootstrap median |
|---|---:|---:|---:|
| L=6 vs 8 | 3.900 | 0.7995 | 3.875 |
| L=8 vs 10 | 3.833 | 0.7020 | 3.833 |
| L=10 vs 12 | none | 0.1565 | 4.000 |

The third pair has no observed crossing; a crossing appears in only about 16% of bootstrap resamples. Its conditional interval/median is consequently weak evidence and should not be interpreted as a stable crossing estimate. Even for the first two pairs, the interval is bounded by the coarse bracket endpoints and the 10-seed binomial intervals are broad.

## Reproduction

From the project directory:

```bash
python stage11_statistical_audit.py \
  --input data/stage10_critical_window_finite_size.csv \
  --output-dir outputs/stage11 \
  --resamples 4000
```

The script writes a JSON report, ensemble and crossing CSV files, and two figures. Stage 10's experiment driver also embeds statistical summaries and writes `class_d_ensemble_statistics.csv` and `class_d_pairwise_crossings.csv` when it is run.

## Scientific limitations

These data do not establish a thermodynamic phase transition, critical exponent, universal critical disorder, mobility gap, or localization length. No one-parameter scaling collapse is fit: the disorder grid is coarse, the ensemble size is ten at each `(L,W)`, and the observed crossing stability is size-pair dependent. A stronger study needs denser disorder sampling, substantially larger ensembles and lattice sizes, convergence checks for Bott and gap calculations, and independent finite-size scaling diagnostics.
