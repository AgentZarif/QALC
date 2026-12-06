# QALC 0.10.0 — Stage 20 release notes

QALC 0.10.0 adds an exact similarity reduction of the real, zero-energy, nearest-neighbour spinless Kitaev Majorana recurrence to the one-dimensional Anderson equation. It exposes the effective Anderson hopping, similarity scale, clean Majorana Lyapunov offset, AR(1) disorder power spectrum, and the generic-energy weak-disorder Born/Thouless coefficient.

Stage 20 evaluates seven unit-variance disorder models at three generic in-band wave numbers and eight weak-disorder amplitudes, using 64 paired seeds and lengths 4,096, 8,192, and 16,384. The direct Anderson projective solver is compared with the transformed Kitaev QR recurrence. The numerical fit includes both quadratic and quartic terms, `gamma = c2*sigma^2 + c4*sigma^4`, and seed-bootstrap intervals.

The leading Born coefficient lies inside the seed-bootstrap 95% interval for 20 of 21 model/wave-number combinations at length 16,384. One case (`rho=+0.8`, `k/pi=0.655`) narrowly misses. The maximum finite-length mapping residual is `2.50e-4`. These are finite-length consistency checks, not a claim of exact finite-length equality or a new localization law.

The generic-energy formula is not applied at the exact band centre, band edges, or selected low-denominator rational wave numbers. Kappus–Wegner and related rational-wave-number anomalies are prior results. The stage is a computational validation of established localization theory, not a new physical discovery, thermodynamic phase boundary, or universality claim.

See `QALC_0.10.0_RELEASE_REPORT.md`, `docs/ANDERSON_REDUCTION.md`, and the raw CSVs under `data/stage20/`.
