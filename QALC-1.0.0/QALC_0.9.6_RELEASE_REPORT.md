# QALC 0.9.6 — Stage 16 release report

## Scope

Stage 16 studies the finite-size disorder dependence of the signed zero-energy Majorana Lyapunov exponent in the real, nearest-neighbour, spinless Kitaev chain. The Hamiltonian parameters are `t = 1` and `Delta = 0.5`; onsite disorder is iid uniform on `[-W, W]`.

The main ensemble uses lengths `L = 128, 256, 512, 1024`, disorder amplitudes `W = 0, 1, 2, 2.5, 3, 3.25, 3.5, 3.75, 4`, positive chemical potentials from 0 to 4 in increments of 0.25, and eight independent seeds `(11, 23, 37, 47, 59, 61, 73, 83)`. The same disorder sequence is reused by prefix across all lengths and chemical potentials. There are 4,896 transfer samples. Each mean exponent and each positive-chemical-potential crossing has a 95% percentile interval from 2,000 seed-level bootstrap resamples; crossing bootstrap resamples preserve the within-seed correlations across the full chemical-potential curve.

## Main observations

- The clean positive-chemical-potential crossing converges from `1.99629` at `L=128` to `1.99955` at `L=1024`, consistent with the exact clean transition `|mu| = 2|t| = 2`.
- At `L=1024`, the interpolated positive crossing estimates are `2.15906` at `W=1`, `2.27130` at `W=2`, `2.02171` at `W=2.5`, `1.65846` at `W=3`, `1.29762` at `W=3.25`, and `0.53214` at `W=3.5`.
- The corresponding conditional 95% seed-bootstrap intervals are `[2.14514, 2.17265]` at `W=1`, `[2.23777, 2.30267]` at `W=2`, `[1.94587, 2.07827]` at `W=2.5`, `[1.53407, 1.78043]` at `W=3`, `[1.12388, 1.43378]` at `W=3.25`, and `[0.17360, 0.74170]` at `W=3.5`.
- At `W=3.5`, the positive-crossing estimate is strongly length-dependent at smaller sizes: at `L=128`, 50.8% of bootstrap resamples have no resolved positive-width topological window; at `L=1024`, that fraction is 2.75%.
- At `W=3.75` and `W=4`, all bootstrap resamples at every tested length report no resolved positive-width topological window at `mu=0`. In this finite-size ensemble, the suppression/collapse region is therefore bracketed between `W=3.5` and `W=3.75`; this is not a certified thermodynamic critical disorder.

Critical estimates are interpolated on a 0.25 chemical-potential grid. The reported intervals are conditional on bootstrap samples that actually resolve a positive-chemical-potential crossing. Separate columns report the fraction with no resolved topological window or a crossing above the scanned grid. A zero estimate with status `NO_RESOLVED_TOPOLOGICAL_WINDOW` is not a measured transition at `mu=0`.

The critical-curve plot is saved as `data/stage16/stage16_critical_mu_vs_disorder.png`.

## Independent spot checks

The selected Stage 16 cross-validation contains 120 matched samples over five disorder amplitudes, two probe points per amplitude, six seeds, and lengths 64 and 128:

- Pfaffian parity switch defined: `120/120`.
- Reflection parity defined: `80/120`.
- Signed transfer index defined: `106/120`.
- All three defined: `80/120`.
- Agreement among all three when defined: `80/80`.

Undefined results remain undefined. This spot check tests consistency around the selected parameter points; it does not prove the entire disorder phase boundary.

The maximum Majorana transfer exponent-sum residual is `3.09e-14`. The new batched transfer-grid routine was separately compared against the original scalar QR solver for clean and disordered profiles, with agreement to 12 decimal places in regression tests.

## Validation

The full suite passes `250` tests, with `53` subtests. The package is tested through clean source and ZIP extraction and wheel import/functional smoke tests; see the validation and packaging logs in the release bundle.

## Scientific limitations

1. Only the real-pairing nearest-neighbour spinless 1D Kitaev chain is covered.
2. Disorder is iid uniform onsite scalar disorder; correlated, off-diagonal, and pairing disorder are not included.
3. Eight seeds are still a modest ensemble. Bootstrap intervals quantify seed-sampling uncertainty, not all systematic error or rare-region uncertainty.
4. Lyapunov exponents are estimated on finite prefixes. Their length drift is visible and remains significant near `W=3.5`.
5. Chemical-potential roots are linearly interpolated on a finite grid. Resolution is limited by the 0.25 grid spacing and finite-size bias.
6. Reflection parity is only assigned when the reflection block passes unitarity and particle-hole checks. The PBC/APBC Pfaffian and recurrence have their own assumptions.
7. No thermodynamic phase boundary, universal disorder threshold, new topological phase, or original physics discovery is claimed.

## Reproducibility

Run from the project root:

```bash
python stage16_disorder_finite_size.py
pytest -q
```

The default run writes realization data, ensemble summaries, critical-curve estimates, selected three-way spot checks, and JSON metadata under `data/stage16/`.
