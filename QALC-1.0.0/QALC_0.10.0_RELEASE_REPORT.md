# QALC 0.10.0 — Stage 20 research and validation report

## Executive summary

QALC 0.10.0 adds an exact similarity reduction between the real, zero-energy, nearest-neighbour spinless Kitaev Majorana recurrence and the one-dimensional Anderson equation. Stage 20 then tests the established generic-energy weak-disorder localization coefficient against direct projective propagation of that Anderson equation.

This is a numerical validation of established localization theory. It is not a new localization law, a thermodynamic phase-boundary determination, a universality result, or an original physical discovery.

## 1. Exact Kitaev-to-Anderson reduction

For real hopping and pairing with \(|t|>|\Delta|>0\), define

\[
 a=|t|+|\Delta|,\qquad b=|t|-|\Delta|,\qquad
 q=\sqrt{b/a},\qquad J=\sqrt{ab}=\sqrt{t^2-\Delta^2}.
\]

The zero-energy Majorana recurrence is

\[
 a\psi_{j+1}+(\mu-V_j)\psi_j+b\psi_{j-1}=0.
\]

With \(\psi_j=q^j\phi_j\), the identity \(aq=b/q=J\) gives

\[
 J(\phi_{j+1}+\phi_{j-1})+(\mu-V_j)\phi_j=0.
\]

This is the one-dimensional Anderson equation with energy \(E=-\mu\), hopping \(J\), and onsite potential \(U_j=-V_j\). The transfer matrices satisfy an exact one-step similarity relation. In the infinite-length Lyapunov limit,

\[
 \boxed{\Lambda_{\rm M}=\log q+\gamma_{\rm A}.}
\]

The software tests the one-step matrix identity and compares finite products using the same disorder profiles. At finite length, the endpoint conditioning contributes a bounded correction to the measured exponents; it is not set to zero by construction.

## 2. Generic-energy weak-disorder prediction

For zero-mean stationary disorder \(V_j=\sigma\xi_j\), unit variance, and normalized power spectrum

\[
 S(Q)=\sum_{\ell=-\infty}^{\infty} C_\ell e^{-iQ\ell},
\]

the generic-energy leading term is

\[
 \boxed{\gamma_{\rm A}(E)=
 \frac{\sigma^2 S(2k)}{8J^2\sin^2 k}+o(\sigma^2),\qquad
 E=2J\cos k=-\mu.}
\]

For a unit-variance stationary Gaussian AR(1) sequence with lag-one correlation \(\rho\),

\[
 S_\rho(Q)=\frac{1-\rho^2}{1+\rho^2-2\rho\cos Q}.
\]

The factor \(S(2k)\) expresses the disorder spectral weight that backscatters a clean wave between \(k\) and \(-k\). The prediction is excluded at the exact band centre, at band edges, and at selected low-denominator rational wave numbers. The Kappus–Wegner band-centre anomaly and further rational-wave-number anomalies are established prior results; the generic expansion must not be applied blindly in those regimes.

## 3. Stage 20 design

- Model: real spinless Kitaev chain with \(t=1\), \(\Delta=0.5\), and three nonzero chemical potentials corresponding to \(k/\pi=0.655,0.677,0.760\).
- Disorder ensembles: iid box, iid Gaussian, iid binary, and Gaussian AR(1) with \(\rho=+0.5,+0.8,-0.5,-0.8\).
- Disorder amplitudes: eight standard deviations from 0.025 through 0.14.
- Realizations: 64 paired disorder seeds per ensemble.
- Nested lengths: 4,096, 8,192, and 16,384 sites.
- Bootstrap: 2,000 seed-level resamples, preserving each seed's pairing across disorder strengths.
- Numerical fit: \(\gamma_{\rm A}(\sigma)=c_2\sigma^2+c_4\sigma^4\), fit over the seven amplitudes through \(\sigma=0.12\). The quartic term reduces finite-window curvature bias in the estimate of \(c_2\).
- Implementations: direct projective Anderson propagation, plus a transformed Majorana QR calculation on the same profiles. Optional Numba acceleration is used when installed; a NumPy fallback is retained and tested.

The full run produced 32,256 sample rows, 504 summary rows, 21 Born-prediction rows, 21 weak-disorder fit rows, and 504 mapping-audit rows.

## 4. Results at length 16,384

The table averages the fitted \(c_2\) and the theoretical Born coefficient over the three selected wave numbers. `Agreement` counts how many of the three model/wave-number-specific Born coefficients lie inside the seed-bootstrap 95% interval for the fitted \(c_2\).

| Disorder model | Mean fitted \(c_2\) | Mean Born \(c_2\) | Agreement |
|---|---:|---:|---:|
| Box iid | 0.27324 | 0.26670 | 3/3 |
| Gaussian iid | 0.26777 | 0.26670 | 3/3 |
| Binary iid | 0.27231 | 0.26670 | 3/3 |
| Gaussian AR(1), \(\rho=+0.5\) | 0.14056 | 0.13846 | 3/3 |
| Gaussian AR(1), \(\rho=+0.8\) | 0.05422 | 0.04961 | 2/3 |
| Gaussian AR(1), \(\rho=-0.5\) | 0.22495 | 0.21683 | 3/3 |
| Gaussian AR(1), \(\rho=-0.8\) | 0.08792 | 0.08886 | 3/3 |

Overall, 20 of 21 model/wave-number combinations contain the leading Born coefficient within the seed-bootstrap 95% interval. One comparison does not: Gaussian AR(1) with \(\rho=+0.8\) at \(k/\pi=0.655\). Its fitted \(c_2\) is 0.03560 (95% interval 0.03048–0.04093), while the Born value is 0.03025. The discrepancy is modest in absolute terms but is not inside that interval. Possible explanations include finite-length convergence, finite-disorder corrections, and sensitivity near a low-denominator rational wave number; the current data do not distinguish these explanations.

The maximum finite-length discrepancy in the mapping audit is \(2.4975\times10^{-4}\), with median absolute residual \(2.1537\times10^{-5}\). This is consistent with the expected bounded endpoint-conditioning effect divided by finite chain length. It is an implementation consistency check because the two formulations are related by an exact similarity transformation—not an independent physical invariant.

Empirical profile audits are close to their intended ensembles: mean empirical variances range from approximately 0.9971 to 1.0008, and measured lag-one correlations closely track the targets \(0,\pm0.5,\pm0.8\).

## 5. Interpretation and limitations

1. The weak-disorder coefficient's dependence on the disorder power spectrum is visible across the four AR(1) ensembles and agrees with the leading \(S(2k)\) prediction in most tested cases.
2. The leading quadratic coefficient is largely consistent across iid box, Gaussian, and binary disorder at equal variance. This is expected for a second-order weak-disorder result. The current finite-length and seed counts do not establish a precise higher-order distribution-dependent correction.
3. One of 21 model/wave-number fits misses its nominal seed-bootstrap interval. It is reported, not omitted or averaged away.
4. The fit uses a finite interval of disorder amplitudes and includes a quartic correction. The seed bootstrap does not include every possible model/systematic uncertainty, including finite-length bias, wave-number resonance effects, or uncertainty in the asymptotic extrapolation.
5. The selected wave numbers are generic in-band points according to the code's documented low-denominator guard, not a proof that all commensurability effects are absent.
6. No thermodynamic phase boundary, universal critical exponent, or new localization mechanism is established.

## 6. Reproducibility and validation

Run the complete Stage 20 experiment from the project root:

```bash
python stage20_anderson_weak_disorder.py --output data/stage20 --length 16384 --seeds 64 --bootstrap 2000
```

Install optional acceleration with `pip install 'qalc-research-prototype[acceleration]'`. Without Numba, the tested NumPy fallback runs the same recurrence.

The 0.10.0 unified regression suite contains 281 tests. ZIP, source archive, and wheel validation results are recorded alongside this report and in `QALC_0.10.0_VALIDATION.json`.

## 7. References

- M. Kappus and F. Wegner, “Anomaly in the Band Centre of the One-Dimensional Anderson Model,” *Zeitschrift für Physik B* 45, 15–21 (1981). https://doi.org/10.1007/BF01294272
- B. Derrida and E. Gardner, “Lyapounov exponent of the one dimensional Anderson model: weak disorder expansions,” *Journal de Physique* 45, 1283–1295 (1984). https://doi.org/10.1051/jphys:019840045080128300
- F. M. Izrailev, A. A. Krokhin, and N. M. Makarov, “Anomalous Localization in Low-Dimensional Systems with Correlated Disorder,” *Physics Reports* 512, 125–254 (2012). https://doi.org/10.1016/j.physrep.2011.11.002

**Scope statement:** QALC 0.10.0 is a finite-system computational research prototype that validates a known asymptotic localization formula in selected regimes. It is not an ab-initio electronic-structure package and this release does not claim an original physics discovery.
