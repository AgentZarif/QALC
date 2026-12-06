# Stage 17 — focused disorder scaling at mu = 0

`stage17_mu_zero_collapse.py` measures the largest zero-energy Majorana Lyapunov exponent along the mu=0 line for a fine grid of iid uniform onsite-disorder amplitudes. It uses one independent standardized disorder profile per seed; each W rescales that same profile, and each length uses a nested prefix. This common-random-number design reduces avoidable between-W noise and is retained during paired-seed bootstrap resampling.

The batched explicit 2x2 Gram-Schmidt QR update is compared with the existing scalar `kitaev_majorana_transfer_lyapunov` routine in unit tests. For each length, the script reports mean exponents, seed standard deviations, bootstrap confidence intervals, and realization fractions on either side of a configurable near-zero tolerance. It interpolates the first negative-to-nonnegative crossing of the ensemble-mean exponent and bootstraps that crossing using the same seed indices across the W grid.

The output distinguishes a resolved crossing, no resolved topological window in the scan, and a crossing outside the scan. It also reports bootstrap samples with multiple sign changes, since non-monotone finite-sample curves make a single crossing estimate less reliable.

Scope: real nonzero nearest-neighbour pairing, spinless Kitaev chain, scalar iid uniform onsite disorder, and finite chain lengths. Bootstrap intervals quantify seed-sampling uncertainty only. The crossing is grid-interpolated and may drift with length; it is not a thermodynamic critical disorder estimate or a universality claim.

The default Stage 17 run uses 128 seeds, 31 W values from 3.25 to 4.00, and lengths 256, 512, 1024, 2048, and 4096. It uses 5,000 paired-seed bootstrap samples per length. A disjoint split-half seed-bank comparison is written to `stage17_seed_bank_robustness.csv`. Selected near-critical points are compared with the independent PBC/APBC Pfaffian and open-chain reflection diagnostics in `stage17_nearcritical_threeway_spotchecks.csv`; reflection is frequently undefined when transmission is non-negligible.

The resulting finite-size crossing estimates are around W = 3.54–3.57 over the tested lengths. Their uncertainty intervals overlap substantially, but this numerical stability over the tested range is not a proof of an infinite-chain critical point.
