# QALC 0.9.7 — Stage 17 release report

## Executive result

Stage 17 focuses the disordered, real-pairing, nearest-neighbour spinless Kitaev chain on the zero-chemical-potential line. The study estimates the finite-length zero of the ensemble-mean largest Majorana Lyapunov exponent as onsite disorder is increased.

Across five chain lengths from 256 to 4096, 128 independent disorder seeds, and 31 disorder amplitudes from 3.25 to 4.00 in steps of 0.025, the study evaluated **19,840 transfer samples**. For each length, the ensemble-mean curve has one resolved negative-to-nonnegative crossing. All 5,000 paired-seed bootstrap resamples at each length resolve a crossing inside the scanned interval; none has multiple sign changes.

These estimates are finite-size, finite-grid results. They are not a thermodynamic critical-disorder determination.

## Model and numerical method

The model is the spinless nearest-neighbour Kitaev chain with real hopping `t=1`, real pairing `Delta=0.5`, and `mu=0`. Onsite disorder is iid uniform on `[-W,W]`.

For each seed, QALC generates one standardized iid profile with entries in `[-1,1]`. Each disorder amplitude rescales that same profile by `W`; each chain length uses a nested prefix. This common-random-number design pairs the same seed realization across disorder amplitudes and lengths.

A new batched explicit 2x2 QR recurrence evaluates many seed profiles simultaneously. Its positive-diagonal Gram-Schmidt update was unit-tested against the existing scalar `kitaev_majorana_transfer_lyapunov` routine. The largest and smallest exponents obey the determinant identity, whose maximum measured residual in this ensemble is `7.11e-15`.

For each length, 5,000 paired-seed bootstrap resamples use the same resampled seed indices across the full W curve. The estimated crossing is the first linearly interpolated zero from negative to nonnegative ensemble-mean exponent. Confidence intervals are conditional on bootstrap resamples with a resolved crossing in the scanned W interval.

## Main results

| Length L | Estimated Wc at mu=0 | 95% seed-bootstrap interval |
|---:|---:|---:|
| 256 | 3.5393 | 3.5038–3.5738 |
| 512 | 3.5606 | 3.5369–3.5856 |
| 1,024 | 3.5692 | 3.5519–3.5876 |
| 2,048 | 3.5724 | 3.5591–3.5861 |
| 4,096 | 3.5629 | 3.5535–3.5729 |

The point estimates vary non-monotonically with length, but the bootstrap intervals overlap substantially. The data are consistent with a finite-size crossing near `W ≈ 3.56` for this specific model and disorder distribution. A thermodynamic extrapolation is not warranted from five lengths and a single interpolation prescription.

### Disjoint seed-bank robustness

The 128 seeds were split into two disjoint banks of 64. Their crossing estimates are close at larger lengths:

| Length L | Bank A | Bank B | All 128 |
|---:|---:|---:|---:|
| 256 | 3.5485 | 3.5272 | 3.5393 |
| 512 | 3.5712 | 3.5501 | 3.5606 |
| 1,024 | 3.5662 | 3.5722 | 3.5692 |
| 2,048 | 3.5725 | 3.5724 | 3.5724 |
| 4,096 | 3.5593 | 3.5661 | 3.5629 |

This split is a robustness check, not a replacement for the paired bootstrap confidence intervals.

### Near-critical independent invariant checks

A selected near-critical audit used 48 matched samples at `W = 3.50, 3.55, 3.60`, lengths 64 and 128, and eight seeds. Results:

- PBC/APBC Pfaffian parity switch defined: **48/48**.
- Majorana transfer classification defined: **27/48**.
- Two-terminal reflection parity defined: **1/48**.
- All three defined together: **1/48**.
- Agreement in the one fully defined sample: **1/1**.

The low reflection-defined fraction is expected to limit the utility of a reflection-only invariant in this finite near-critical regime: appreciable transmission means the reflection block is not unitary enough to assign the parity. Undefined values are retained, not recoded as trivial.

## Validation

- Full QALC regression suite: **256 tests passed**.
- Stage 17 includes tests of explicit QR against the scalar recurrence at several nested lengths, clean-chain exponent identity, crossing status handling, output generation, near-critical spot-check output, and invalid input rejection.
- The maximum exponent-sum residual across the production ensemble is `7.11e-15`.
- Clean ZIP extraction and clean source-archive extraction are validated in the release logs.
- The wheel is installed into an isolated target and the Stage 17 module is smoke-tested.

## Limitations

1. This is one model: real nearest-neighbour pairing in a spinless Kitaev chain.
2. Disorder is iid uniform scalar onsite disorder only.
3. The exponent is measured over finite prefixes; rare-region effects and finite-size bias remain possible.
4. The crossing is linearly interpolated on a 0.025-wide W grid.
5. The bootstrap resamples seed identities; it does not quantify all systematic uncertainty.
6. The common-random-number design intentionally correlates each seed across W and L; bootstrap resampling preserves these correlations.
7. Five lengths and one mean-exponent crossing criterion do not establish a universal critical exponent or thermodynamic transition.

## Reproduction

From the project root:

```bash
python stage17_mu_zero_collapse.py
python -m unittest discover -q
```

The run writes transfer-level CSV, ensemble summaries, critical-W estimates, seed-bank robustness, near-critical three-way spot checks, figures, and JSON metadata under `data/stage17/`.
