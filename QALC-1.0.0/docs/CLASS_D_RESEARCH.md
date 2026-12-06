# Stage 10 — Class-D parity, boundary twists, scaling, and disorder


> **0.9.1 statistical clarification:** The historical Stage 10 `topological_index_fraction` counted only `Bott=+1`; it was not the total nontrivial fraction. Stage 11 now counts either nonzero sign as nontrivial, retains signed outcomes separately, and keeps undefined calculations distinct. The preserved sample contains one `Bott=-1` realization at `L=6, W=4.0`; see [`STATISTICAL_AUDIT.md`](STATISTICAL_AUDIT.md) for corrected fractions and uncertainty.

QALC 0.9.0 extends the square-lattice spinless chiral `p_x + i p_y` model with four research diagnostics intended to be compared rather than treated as interchangeable:

1. **Four-TRIM Pfaffian parity.** At particle-hole-invariant momenta `K`, the two-band matrix `A(K)=H(K) tau_x` is antisymmetric. The product `product_K sign Pf[A(K)]` returns `(-1)^C` for this gapped two-band model. The implementation includes a pivoted skew-elimination Pfaffian and rejects zero Pfaffians at gap closings. It is not a generic invariant for arbitrary multiband, weak, crystalline, or interacting systems.
2. **Boundary-twist spectral scan.** `chiral_pwave_square_lattice(..., boundary="periodic", twist_x=..., twist_y=...)` applies `exp(i theta)` to oriented seam hopping and p-wave pair bonds; reverse normal hopping is conjugated and reverse pairing remains antisymmetric. The spectrum is checked for Hermiticity and particle-hole symmetry at each angle. The 0-to-2-pi scan reports low-energy levels and the occupied/unoccupied gap. It is a finite-system spectral-sensitivity diagnostic, not a quantized response, parity pump, or proof of protected Majorana modes.
3. **Finite-size Bott scaling.** `finite_size_bott_scaling` preserves every individual sample and reports the Bott index, defined fraction, and minimum positive quasiparticle energy for each lattice size. It does not fit or extrapolate a thermodynamic limit automatically.
4. **Disorder and IPR scan.** `disorder_class_d_sweep` records Bott results, spectral gaps, and near-zero physical-site inverse participation ratios. IPR is a finite-size localization proxy. It does not establish a mobility gap; demonstrating a mobility gap requires more systematic size scaling, energy-resolved localization analysis, and stability checks.

## Basis convention

The particle-first Nambu matrix is

\[
\mathcal H_{\rm BdG}=\begin{pmatrix}h&\Delta\\-\Delta^*&-h^*\end{pmatrix},\qquad \Delta^T=-\Delta,
\]

with particle-hole operator `C = tau_x K`. The twist implementation preserves the same convention.

## Reproduction

```bash
python -m unittest test_class_d -v
python test_qalc.py
python stage10_class_d_research.py --output-dir outputs/stage10
```

For a faster smoke test:

```bash
python stage10_class_d_research.py --compact --output-dir outputs/stage10_compact
```

All sweep outputs include raw CSV rows and a JSON report. Numerical findings must be quoted together with the finite sizes, disorder distribution, and seeds used.

The Stage 10 full sweep is preserved under `data/stage10_*.csv` and `data/qalc_0.9.0_stage10_validation.json`; the generated figures are in `figures/FIG7` through `FIG11`. A small API-oriented example is available at `examples/class_d_research_quickstart.py`.




## Stage 12 — Transfer-matrix localization (0.9.2)

The 0.9.2 extension adds a quasi-1D transfer-matrix calculation to complement, not replace, the finite-system IPR, Bott, and spectral-gap diagnostics above. It reports QR-stabilized Lyapunov exponents and `xi_M/M` for strips with finite open transverse width. Because the width-four clean strip at the demonstration parameters has a very small sampled band gap, its large localization-length estimates require careful convergence checks. See [`TRANSFER_MATRIX.md`](TRANSFER_MATRIX.md) and [`RELEASE_0.9.2.md`](../RELEASE_0.9.2.md).
