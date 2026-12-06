# QALC 0.9.3 release notes

## Stage 13 — Two-lead class-D scattering diagnostics

QALC now constructs a two-lead wide-band scattering matrix from a finite spinless BdG Hamiltonian. It checks full scattering unitarity and zero-energy particle-hole symmetry, transforms the left reflection block into a Majorana basis, and reports a determinant parity only when that reflection block is numerically unitary.

The seeded Stage 13 audit contains 12 samples (two geometries, two clean parameter regimes, three disorder seeds). In this run, the full scattering matrix had maximum unitarity residual `4.62e-15` and maximum particle-hole residual `1.78e-15`. Only 3/12 samples had sufficiently unitary left reflection blocks for a parity assignment; 9/12 were correctly left undefined because finite transmission was appreciable.

This is an important negative result: for a 2D chiral p-wave strip, edge-mediated transmission can obstruct a unitary reflection-only classification. The code does not equate the reflection parity with the 2D Chern number.

## Validation

- Unified regression suite: 228 tests passed.
- Stage 13 audit: 12 seeded samples, strict JSON and CSV outputs.
- The scattering matrix was unitary to numerical precision and respected particle-hole symmetry in the tested ensemble.
- Reflection parity is conditional; undefined results are retained, not coerced.

## Scope

The scattering model uses idealized wide-band leads attached to the two longitudinal boundaries. It is a finite-size diagnostic, not a proof of a thermodynamic mobility gap or a new topological phase. The reflection determinant should be interpreted only after geometry and size convergence and a suitable bulk localization argument.
