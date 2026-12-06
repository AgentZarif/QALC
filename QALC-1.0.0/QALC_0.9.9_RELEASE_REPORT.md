# QALC 0.9.9 — Stage 19 research and validation report

## Executive summary

QALC 0.9.9 adds a pole-safe projective Riccati propagation of the zero-energy Majorana recurrence and uses it to cross-check the existing 2x2 QR calculation. The disorder survey is expanded from the Stage 18 set to seven models: box iid, Gaussian iid, binary iid, and stationary Gaussian AR(1) disorder with lag-one correlations +0.5, +0.8, -0.5, and -0.8.

The Stage 19 production run contains **102,480 transfer samples**: 7 models × 48 independent seeds × 61 onsite-disorder standard deviations × 5 chain lengths (128, 256, 512, 1024, 2048). The maximum absolute difference between the QR largest exponent and the projective Riccati growth estimate was **0.0 at the reported floating-point precision** across this ensemble.

Important interpretation: QR and Riccati are different numerical implementations of the *same* scalar Majorana recurrence. The Riccati implementation propagates a single homogeneous projective vector and accumulates its logarithmic norm; the QR implementation propagates a full 2×2 basis and estimates both exponents. This is a useful implementation cross-check, not an independent topological invariant or independent physical confirmation.

## Mathematical method

For the real nearest-neighbour spinless Kitaev chain, the zero-energy Majorana recurrence used by QALC is

\[
(|t|+|\Delta|)\psi_{j+1}+(\mu-V_j)\psi_j+(|t|-|\Delta|)\psi_{j-1}=0.
\]

Writing \(r_j=\psi_j/\psi_{j-1}\) gives

\[
r_{j+1}=-\frac{\mu-V_j}{|t|+|\Delta|}
-\frac{|t|-|\Delta|}{|t|+|\Delta|}\frac{1}{r_j}.
\]

The new routine does not divide by \(\psi_{j-1}\) explicitly. It evolves the homogeneous pair \((\psi_j,\psi_{j-1})\), rescales this pair at every step, and accumulates the logarithm of each rescaling factor. This handles Riccati chart poles without numerical infinities. A generic initial direction converges toward the dominant projective direction; finite-length convergence remains a numerical issue, which is why the comparison is repeated across lengths.

## Disorder ensembles

All models have theoretical onsite variance \(\sigma^2\) at fixed \(\sigma\):

| Model | Onsite distribution | Target lag-one correlation |
|---|---|---:|
| Box iid | Uniform on \([-\sqrt{3}\sigma,+\sqrt{3}\sigma]\) | 0 |
| Gaussian iid | Normal with variance \(\sigma^2\) | 0 |
| Binary iid | Equiprobable \(-\sigma,+\sigma\) | 0 |
| Gaussian AR(1) | Stationary Gaussian | +0.5 |
| Gaussian AR(1) | Stationary Gaussian | +0.8 |
| Gaussian AR(1) | Stationary Gaussian | -0.5 |
| Gaussian AR(1) | Stationary Gaussian | -0.8 |

Profile audits confirm the expected empirical lag-one correlations across seeds: approximately -0.0004 (box iid), -0.0006 (Gaussian iid), +0.0050 (binary iid), +0.4971 (+0.5), +0.7954 (+0.8), -0.4984 (-0.5), and -0.8008 (-0.8). Empirical variance fluctuates around the common theoretical value for finite samples.

## Critical sigma estimates

The table reports the first linearly interpolated zero crossing of the ensemble-mean largest Lyapunov exponent at \(\mu=0\). The 95% confidence intervals are seed-bootstrap intervals conditional on resamples with a resolved crossing.

| Disorder model | L=128 | L=256 | L=512 | L=1024 | L=2048 |
|---|---:|---:|---:|---:|---:|
| Box iid | 2.0576 | 2.0609 | 2.0405 | 2.0440 | 2.0497 |
| Gaussian iid | 2.3541 | 2.3432 | 2.3660 | 2.3596 | 2.3634 |
| Binary iid | 1.6070 | 1.6064 | 1.6130 | 1.6118 | 1.6127 |
| Gaussian AR(1), +0.5 | 2.4407 | 2.4674 | 2.4716 | 2.4717 | 2.4701 |
| Gaussian AR(1), +0.8 | 2.4970 | 2.5424 | 2.5452 | 2.5250 | 2.5336 |
| Gaussian AR(1), -0.5 | 2.0774 | 2.1288 | 2.1090 | 2.1310 | 2.1477 |
| Gaussian AR(1), -0.8 | 1.8025 | 1.8492 | 1.8554 | 1.8315 | 1.8414 |

At \(L=2048\):

| Disorder model | \(\sigma_c\) | 95% seed-bootstrap interval |
|---|---:|---:|
| Box iid | 2.0497 | 2.0379–2.0609 |
| Gaussian iid | 2.3634 | 2.3450–2.3801 |
| Binary iid | 1.6127 | 1.6093–1.6162 |
| Gaussian AR(1), +0.5 | 2.4701 | 2.4545–2.4851 |
| Gaussian AR(1), +0.8 | 2.5336 | 2.5105–2.5572 |
| Gaussian AR(1), -0.5 | 2.1477 | 2.1321–2.1649 |
| Gaussian AR(1), -0.8 | 1.8414 | 1.8156–1.8656 |

All 2,000 bootstrap resamples per model and tested length resolved a crossing within the scanned sigma interval 1.30–2.80. The finite-size estimates are relatively stable from L=256 onward, although some drift remains, especially for the Gaussian AR(1) models.

## Paired-by-seed-index comparisons at L=2048

Each model's profiles are generated independently using a model-specific SeedSequence stream; seed indices are used as bootstrap blocks for model contrasts. The reported contrasts are differences in seed-wise interpolated crossings, right model minus left model.

| Contrast | Mean difference | 95% bootstrap interval |
|---|---:|---:|
| Gaussian iid − box iid | +0.3143 | +0.2935 to +0.3345 |
| Binary iid − box iid | -0.4372 | -0.4480 to -0.4266 |
| AR(1) +0.5 − box iid | +0.4209 | +0.4021 to +0.4397 |
| AR(1) +0.8 − box iid | +0.4857 | +0.4593 to +0.5116 |
| AR(1) -0.5 − box iid | +0.0994 | +0.0755 to +0.1233 |
| AR(1) -0.8 − box iid | -0.2071 | -0.2326 to -0.1808 |
| AR(1) +0.8 − AR(1) +0.5 | +0.0648 | +0.0366 to +0.0942 |
| AR(1) -0.8 − AR(1) -0.5 | -0.3065 | -0.3375 to -0.2756 |

The positive-correlation ensembles exhibit larger estimated crossing sigma than iid Gaussian disorder; negative correlation shifts the estimate downward. The binary iid threshold is also substantially below the box and Gaussian iid values despite equal theoretical variance. This indicates strong sensitivity to the disorder process beyond its variance alone, within this finite-size model and parameter range.

## Tentative physical interpretation

At \(\mu=0\), the clean recurrence has an oscillatory transfer solution with wave number \(k=\pi/2\) for the chosen \(|t|=1, |\Delta|=0.5\) convention. In a weak-disorder scattering picture, backscattering probes disorder spectral weight near \(2k=\pi\). For a stationary unit-variance Gaussian AR(1) process, the discrete power spectrum at \(q=\pi\), under the usual normalization, is proportional to

\[
S(\pi)=\frac{1-\rho}{1+\rho}.
\]

This is smaller for positive \(\rho\) and larger for negative \(\rho\), matching the observed direction of the finite-size crossing shifts. This is a heuristic consistency check only: the reported crossings occur at finite, not infinitesimal, disorder, and no perturbative derivation of the numerical thresholds is supplied here. The binary-versus-continuous iid difference may involve higher moments, discreteness, and resonant effects; Stage 19 does not isolate those mechanisms.

## Validation

- Full regression suite: **271 tests passed**.
- Stage 19 focused tests: 8 passed.
- QR/Riccati maximum absolute exponent difference: 0.0 at reported float precision over all 102,480 samples.
- Disorder profile audits reproduce the theoretical variance and target AR(1) correlations to finite-sample accuracy.
- Clean-chain analytic limits and near-critical undefined classification are tested.
- The clean ZIP and source archive are tested after extraction; the wheel is installed in an isolated target and its Stage 19 imports/workflow smoke-tested.

## Limitations

1. The model is only the real-pairing, spinless, nearest-neighbour Kitaev chain at \(\mu=0\).
2. The Riccati and QR approaches use the same underlying recurrence. They are separate numerical implementations, not independent topological invariants.
3. All disorder processes have equal theoretical variance, but not equal higher moments, tails, or spatial spectra.
4. AR(1) correlations are short-range; long-range correlated disorder is not addressed.
5. Critical sigma values are linearly interpolated first zero crossings on a finite grid.
6. Bootstrap intervals quantify seed variation conditional on the model and tested lengths; they do not include systematic finite-size or model uncertainty.
7. No thermodynamic phase boundary, universality class, or new physical theorem is established.

## Reproducibility

Run the production driver from the project root:

```bash
python stage19_riccati_disorder.py --output data/stage19 --seeds 48 --bootstrap 2000
```

The complete raw dataset, summary tables, paired crossing comparisons, profile audits, figures, and machine-readable audit JSON are included under `data/stage19/`.
