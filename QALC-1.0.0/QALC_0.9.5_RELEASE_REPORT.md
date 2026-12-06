# QALC 0.9.5 — Stage 15 release report

## Summary

QALC 0.9.5 adds two independent finite-size diagnostics for a real, nearest-neighbour spinless Kitaev chain and compares them with the existing open-chain reflection diagnostic:

1. **Reflection parity:** determinant sign of the left reflection block, but only when that block is sufficiently unitary and PHS-compatible.
2. **PBC/APBC Pfaffian switch:** product of real-space Majorana Pfaffian signs for a ring with periodic and antiperiodic boundary conditions.
3. **Signed Majorana recurrence:** sign of the largest QR-stabilized Lyapunov exponent of the zero-energy Majorana recurrence.

All three methods use the exact same onsite-disorder profile prefix at each length. The open-chain and ring boundary geometries differ intentionally because they implement distinct invariant constructions.

## Stage 15 experiment

| Parameter | Values |
|---|---|
| Chain lengths | 32, 48, 64 sites |
| Chemical potentials | -3, -1 |
| Disorder amplitudes | 0, 0.5, 2, 3.5 |
| Disorder seeds | 11, 23, 37 |
| Hopping | 1 |
| Real pairing | 0.5 |
| Lead coupling | 0.8 |
| Samples | 72 |

### Results

- The three diagnostics were simultaneously defined in **58 of 72** samples.
- They agreed in **58 of those 58** simultaneously defined samples.
- The Pfaffian switch and signed recurrence agreed in **67 of 67** samples where both were defined.
- Reflection was defined in 58 samples; the remaining 14 had appreciable transmission / nonunitary reflection and were left unclassified.
- The transfer index was defined in 67 samples; 5 finite-length largest exponents fell inside the `0.03` near-zero threshold.
- Of the 24 matched parameter/seed groups, **17** had all three diagnostics agreeing at every sampled length. The remaining groups include unresolved reflection cases and, at the strongest disorder, length-dependent Pfaffian/transfer classifications.
- In the clean gapped comparison, all **18/18** samples matched the analytic criterion across all three methods.

### Numerical residuals

| Check | Maximum residual |
|---|---:|
| Full scattering-matrix unitarity | 3.99e-13 |
| Reflection PHS | 8.78e-11 |
| Pfaffian BdG Hermiticity | 1.64e-17 |
| Pfaffian BdG particle-hole symmetry | 0 |
| Majorana matrix skew-symmetry | 1.64e-17 |
| Majorana recurrence exponent-sum identity | 8.88e-16 |

The largest reflection-unitarity residual across the *entire* ensemble is 0.907 because the report includes cases where reflection was deliberately declared undefined due to transmission. It must not be read as a failure of full scattering unitarity; the full scattering residual remains near machine precision.

## Mathematical checks

- The real-space Majorana matrix is checked for reality and skew-symmetry before its Pfaffian is evaluated.
- The PBC/APBC seam twist is applied to both the hopping and the oriented p-wave pair bond.
- The Pfaffian sign is accumulated with pivoted skew elimination in logarithmic magnitude form, avoiding direct multiplication of many pivots.
- The recurrence is derived from one zero-energy Majorana sector:

  \[
  (|t|+|\Delta|)\psi_{j+1}+(\mu-V_j)\psi_j+(|t|-|\Delta|)\psi_{j-1}=0.
  \]

- Its two Lyapunov exponents obey the exact determinant identity

  \[
  \lambda_1+\lambda_2=\log\left|\frac{|t|-|\Delta|}{|t|+|\Delta|}\right|,
  \]

  which was checked to a maximum finite-sequence residual of 8.88e-16.
- The recurrence index is left undefined when the largest exponent is within 0.03 of zero. The Pfaffian switch is left undefined when a pivot is numerically singular. Reflection is left undefined when its unitarity/PHS checks fail.

## Validation and packaging

- Full regression suite: **244/244 tests passed**.
- Clean ZIP extraction: validated after repackaging.
- Clean source distribution extraction: validated after repackaging.
- Wheel: built with the available setuptools backend and installed into an isolated target for import/functional smoke testing.

Test environment: Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0. This records the tested environment; it does not imply validation on every supported Python version or dependency combination.

## Limitations

This release is scoped to a one-dimensional, spinless, nearest-neighbour Kitaev chain with real, nonzero pairing and onsite scalar disorder. The recurrence representation is singular at \(|t|=|\Delta|\); this is a limitation of this recurrence formulation, not a physical transition. Finite-length agreement among the three methods is independent cross-validation, not proof of a thermodynamic disordered phase, a critical exponent, or a 2D bulk-boundary correspondence. The 100% three-way agreement applies only to samples where all three diagnostics were defined; 14 of 72 samples were excluded from that conditional statistic because reflection was nonunitary.
