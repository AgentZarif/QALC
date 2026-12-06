# Stage 18 — matched-variance disorder-model audit

## Question

Does the finite-size zero-energy Majorana Lyapunov crossing found for iid box disorder persist at the same disorder variance when the onsite-potential distribution or its spatial correlations are changed?

## Model and conventions

The study uses the real-pairing nearest-neighbour spinless Kitaev chain at chemical potential `mu=0`, with `t=1` and `Delta=0.5` in the default run. Disorder strength is reported as the onsite standard deviation `sigma`.

- `box_iid`: independent uniform variables on `[-sqrt(3)*sigma, +sqrt(3)*sigma]`.
- `gaussian_iid`: independent normal variables with mean zero and variance `sigma**2`.
- `gaussian_ar1_rho_0p500` and `gaussian_ar1_rho_0p800`: stationary Gaussian AR(1) processes with variance `sigma**2` and target lag-one correlations 0.5 and 0.8.

Thus the theoretical onsite variance is matched at fixed `sigma`; finite-sample variances fluctuate and are separately audited. Stage 17's box half-width convention is recovered through `W_box = sqrt(3)*sigma`.

## Numerical method

`_batched_profile_prefix_exponents` applies the zero-energy 2x2 Majorana recurrence using explicit modified Gram-Schmidt QR. All disorder strengths and seed profiles for a given distribution are batched into one time loop. The full Lyapunov spectrum is retained and checked against the exact determinant constraint

`lambda_1 + lambda_2 = log(abs((|t|-|Delta|)/(|t|+|Delta|)))`.

The ensemble mean of the largest exponent is interpolated at its first negative-to-nonnegative crossing. Seed-bootstrap resampling uses the same seed-index draws across sigma, length, and disorder models. CIs are conditional on resolved crossings. Disjoint seed banks are reported separately.

At selected model-specific crossing estimates, finite-ring PBC/APBC Pfaffian and open-chain reflection diagnostics are evaluated on identical disorder-profile prefixes. Undefined outcomes are preserved.

## Default study

- 64 independent seeds;
- chain lengths 256, 512, 1024, 2048;
- sigma grid 1.70 through 2.85 in increments of 0.025;
- 3,000 seed-bootstrap resamples;
- 48,128 transfer samples across four disorder ensembles.

## Scope

The outputs are finite-size, model-specific numerical estimates. Matched variance does not make the full disorder distributions equivalent. Positive short-range correlations are tested only; long-range correlations, off-diagonal disorder, interactions, other pairing structures, and thermodynamic-limit proofs are outside this stage.
