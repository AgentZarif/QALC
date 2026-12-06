# QALC 0.10.0 — Stage 20 release notes

- Added an exact similarity reduction of the real zero-energy spinless Kitaev Majorana recurrence to the 1D Anderson equation.
- Added generic-energy weak-disorder Born/Thouless prediction using the normalized disorder power spectrum at `2k`.
- Added AR(1) power-spectrum calculation and explicit generic-regime guards for band centre, band edges, and selected low-denominator commensurabilities.
- Added direct projective Anderson propagation, transformed-Kitaev QR mapping audit, and a paired-seed finite-window fit `gamma = c2*sigma^2 + c4*sigma^4`.
- Added Stage 20 comparison across seven iid/correlated disorder models, three wave numbers, 64 seeds, and three lengths up to 16,384.
- Added optional Numba acceleration while retaining a tested NumPy fallback.
- Added a derivation and references in `docs/ANDERSON_REDUCTION.md`.

The leading Born coefficient is inside the seed-bootstrap 95% interval for 20/21 model/wave-number combinations at length 16,384. One case is explicitly unresolved. This is a validation of established localization theory, not a new localization law or thermodynamic phase-boundary result.
