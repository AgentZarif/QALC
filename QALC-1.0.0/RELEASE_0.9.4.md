# QALC 0.9.4 release notes

## Stage 14 — Independent 1D class-D reflection validation

QALC now provides `kitaev_chain_reflection_diagnostic`, a two-terminal wide-band scattering diagnostic for the 1D spinless Kitaev chain. It builds the Hamiltonian in QALC's particle-first Nambu convention, checks Hamiltonian Hermiticity/PHS and scattering unitarity/PHS, transforms the left reflection block into a Majorana basis, and assigns the determinant parity only when the reflection block is sufficiently unitary.

For the clean gapped chain, the determinant convention is cross-checked against the analytic criterion `|mu| < 2|t|`: `-1` in the topological regime and `+1` in the trivial regime. At the gap closing, the analytic criterion remains undefined. Lead-coupling tests verify the clean parity is unchanged over the tested coupling range.

The Stage 14 disorder audit uses prefix-matched disorder profiles between finite-chain scattering and the width-one transfer-matrix solver. It tests 108 finite-chain configurations across lengths 24, 48, and 80, three chemical potentials, four disorder amplitudes, and three seeds; it also records 36 transfer-matrix spectra. Of 108 reflection samples, 62 received a parity and 46 were left undefined because reflection was not sufficiently unitary. The clean gapped analytic parity matched in all 18 comparisons.

## Validation

- Unified regression suite: **237 tests passed**.
- Stage 14: 108 finite-chain samples and 36 transfer-matrix samples.
- Maximum full scattering unitarity residual: `3.80e-14`.
- Maximum reflection PHS residual: `2.05e-11`.
- Maximum transfer-matrix zero-energy exponent-pairing residual: `2.60e-4`.
- Added explicit guards for nonzero energy and gapless unpaired chains.
- Clean analytic parity agreement: 18/18.

## Scope

This is a validation benchmark for a finite 1D Kitaev chain. It is not a 2D Chern invariant, a thermodynamic disordered phase diagram, a critical-exponent extraction, or a novelty claim. Undefined reflection parities are retained explicitly.
