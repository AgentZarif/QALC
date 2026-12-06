# QALC 0.8.7 — Two-dimensional chiral p-wave topology

## Scope

This release extends the static BdG layer to a square-lattice spinless chiral
`p_x + i p_y` superconductor. The real-space pair amplitudes are oriented as
`Delta[r,r+x] = Delta` and `Delta[r,r+y] = 1j*Delta`, with the reverse bonds
set by fermionic antisymmetry. The Nambu convention remains
`H_BdG = [[h, Delta], [-Delta.conj(), -h.conj()]]`.

## New capabilities

- Analytic 2×2 Bloch BdG Hamiltonian and clean FHS occupied-band Chern number.
- Sparse open and periodic square-lattice BdG Hamiltonians.
- Periodic finite-system Bott index for the occupied BdG projector.
- Open-flake Bianco–Resta marker with particle/hole contributions combined per physical site.
- In-gap finite-flake eigenstate and boundary-weight diagnostics.
- Reproducible scalar onsite disorder and Stage 9 phase/disorder sweeps.
- CSV/JSON numerical records and phase/disorder plots.

## Validation performed

The release suite includes 19 new Stage 9 tests. The main cross-check compares
the clean Bloch FHS index to the finite-torus Bott index in both topological
and trivial regions. A second independent check compares the periodic finite
BdG spectrum against the full discrete momentum-grid spectrum. Seeded scalar
disorder checks preserve the finite-size Bott index in the tested weak-to-
moderate disorder samples. Open-flake subgap states are checked for boundary
concentration and against a trivial reference model.

These are checks of a defined non-interacting mean-field lattice model. They
are not predictions for a real material, a self-consistent superconducting
calculation, or a proof of protected Majorana modes. In-gap edge weight does
not by itself establish chirality or spectral flow.

## Recorded benchmark results

The default Stage 9 run uses an 8×8 periodic torus for the Bott calculation
and an FHS momentum mesh of 31×31. The eight sampled chemical potentials
`(-5, -3, -2, -1, 1, 2, 3, 5)` give Bloch Chern values
`(0, +1, +1, +1, -1, -1, -1, 0)`. All eight finite-torus Bott indices are
defined and agree with their Bloch values.

For `t=1`, `mu=-2`, `Delta=0.5`, and disorder potential sampled uniformly in
`[-W,+W]`, all 15 runs (five `W` values: 0, 0.1, 0.2, 0.4, 0.6; three seeds
per value) return a defined Bott index of +1. The smallest occupied gap in
these finite 8×8 runs is approximately 1.72. This records persistence for
these tested realizations only; it does not determine a universal disorder
transition.

The open 8×8 topological reference has ten subgap states under the specified
bulk-gap window, with mean boundary probability approximately 0.959. The
matched trivial reference has no states in that window. The open-flake
Bianco–Resta bulk average with one-cell trimming is approximately 0.76, so it
is reported as a finite-size marker estimate rather than an integer-accurate
convergence result.
