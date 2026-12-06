# QALC 0.9.0 — Class-D research diagnostics

## What changed

This is a larger research milestone building on 0.8.7's two-dimensional chiral p-wave BdG lattice model.

- `qalc_class_d.py` adds a pivoted complex Pfaffian and the four-TRIM Pfaffian-product parity indicator for the clean two-band class-D model.
- `qalc_superconducting_topology.py` now accepts periodic x/y boundary twists. The oriented seam hopping and p-wave pair bond both carry `exp(i theta)`; the normal reverse hopping is conjugated and the reverse pairing remains antisymmetric.
- Boundary-twist spectral scans store the low-energy spectrum and minimum positive quasiparticle energy at each angle, with explicit Hermiticity and PHS checks.
- Finite-size Bott scaling reports individual sample indices and spectral gaps without silently extrapolating a thermodynamic limit.
- Disorder scans pair Bott and gap diagnostics with near-zero inverse participation ratios (IPRs), which are explicitly described as localization proxies.
- `stage10_class_d_research.py` reproduces the parity cross-check, finite-size and disorder sweeps, twist scan, CSV/JSON records, and figures.

## Numerical validation

- Unified suite: **199/199 tests passed** (18 new Stage 10 focused tests).
- Four-TRIM Pfaffian parity agrees with FHS Chern parity in **8/8** clean phases.
- Boundary twist: **17** angles from 0 to 2π; all matrices passed Hermiticity and particle-hole checks; the endpoint periodicity residual is approximately `4.56e-17`.
- Coarse 8×8 disorder scan: **33/33** samples produced defined Bott indices.
- Critical-window finite-size study: **120/120** Bott calculations were defined for `L=(6,8,10,12)`, ten fixed seeds, and `W=(3.5,4.0,4.5)`.

The critical-window Bott=+1 sample fractions were:

| L | W=3.5 | W=4.0 | W=4.5 |
|---:|---:|---:|---:|
| 6 | 0.20 | 0.20 | 0.00 |
| 8 | 0.60 | 0.20 | 0.00 |
| 10 | 0.80 | 0.10 | 0.00 |
| 12 | 1.00 | 0.30 | 0.00 |

For this specific finite-size disorder ensemble, the crossover is broad and sample-dependent. The data do **not** determine a universal critical disorder strength. The median minimum positive energy decreases near the crossover, with finite-size and realization fluctuations.

## Scientific limits

The four-TRIM Pfaffian product is the strong Chern-parity check for this clean two-band model, not a general invariant for every multiband, crystalline, interacting, or disordered BdG system. The boundary-twist scan is a finite-system spectral-sensitivity study, not a quantized pump or Majorana-protection invariant. IPR is not proof of a mobility gap. This remains a static non-interacting mean-field model with externally specified pairing, not a self-consistent superconducting solver or an ab-initio materials package.

## Reproduction

```bash
python test_qalc.py
python -m examples.class_d_research_quickstart
python stage10_class_d_research.py --output-dir outputs/stage10
```

All Stage 10 CSV and JSON data are under `data/`, figures under `figures/`, and execution logs under `reports/`.
