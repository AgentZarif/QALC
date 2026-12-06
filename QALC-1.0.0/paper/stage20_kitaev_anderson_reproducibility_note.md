# A reproducible numerical benchmark of the Kitaev–Anderson Lyapunov reduction

**QALC 1.0.0 release-candidate technical note**  
**Status:** software/reproducibility note; not a claim of a new localization law or topological invariant

## Abstract

We document a computational benchmark for the zero-energy Majorana recurrence of a real, nearest-neighbour spinless Kitaev chain with onsite disorder. A non-unitary similarity transformation maps this recurrence to a one-dimensional Anderson equation with effective hopping \(J=\sqrt{t^2-\Delta^2}\), and shifts the forward-growth Lyapunov exponent by \(\log q\), where \(q=\sqrt{(|t|-|\Delta|)/(|t|+|\Delta|)}\). This mapping and the decomposition of the Majorana Lyapunov exponent into superconducting and normal-state contributions are established prior results; our purpose is to make the conventions explicit and test a reproducible implementation. We compare direct Anderson transfer calculations with the generic-energy weak-disorder Born/Thouless coefficient for seven unit-variance disorder ensembles, three wave numbers, eight disorder amplitudes, 64 seeded realizations, and three nested lengths up to 16,384 sites. The preserved dataset contains 32,256 sample rows. At the longest length, the fitted quadratic coefficient contains the theoretical Born coefficient in 20 of 21 seed-bootstrap 95% intervals. The remaining case is Gaussian AR(1) disorder with correlation 0.8 at \(k/\pi=0.655\). An independent transfer-matrix implementation reproduces 4,032 selected raw samples to a maximum absolute difference below \(4.9\times10^{-14}\), and an independent bootstrap refit recovers the same 20/21 outcome. The result is a software validation and finite-size benchmark of known theory, not evidence for a new phase boundary, universality class, or physical discovery.

## 1. Introduction

The Kitaev chain is a canonical one-dimensional model of a spinless topological superconductor. Its end-mode wavefunctions can be studied through a zero-energy Majorana recurrence and an associated transfer matrix. Disorder in the chemical potential connects the decay and oscillation of Majorana modes to one-dimensional Anderson localization.

The transfer-matrix connection is not new. Hegde and Vishveshwara explicitly derive a similarity transformation between the Majorana transfer matrix and a normal tight-binding transfer matrix, and express the Majorana Lyapunov exponent as a sum of superconducting and normal-state contributions [1]. The weak-disorder localization coefficient and its resonance limitations are also established [2–4]. This note does not claim either result as original. It records the convention used by QALC, the numerical implementation, and a reproducible comparison across selected disorder ensembles.

## 2. Model and exact reduction

Consider a real nearest-neighbour Kitaev chain with uniform hopping \(t\), real pairing \(\Delta\), chemical potential \(\mu\), and onsite disorder \(V_j\). For one zero-energy Majorana sector, QALC uses

\[
(|t|+|\Delta|)\psi_{j+1}+(\mu-V_j)\psi_j+(|t|-|\Delta|)\psi_{j-1}=0.
\tag{1}
\]

For \(|t|>|\Delta|>0\), define

\[
a=|t|+|\Delta|,\quad b=|t|-|\Delta|,\quad
q=\sqrt{b/a},\quad J=\sqrt{ab}.
\tag{2}
\]

With \(\psi_j=q^j\phi_j\), one has \(aq=b/q=J\), and Eq. (1) becomes

\[
J(\phi_{j+1}+\phi_{j-1})+(\mu-V_j)\phi_j=0.
\tag{3}
\]

In the standard Anderson convention \(J(\phi_{j+1}+\phi_{j-1})+U_j\phi_j=E\phi_j\), this corresponds to \(E=-\mu\) and \(U_j=-V_j\).

The transfer matrices are

\[
T_{M,j}=\begin{pmatrix}(V_j-\mu)/a&-b/a\\1&0\end{pmatrix},\qquad
T_{A,j}=\begin{pmatrix}(V_j-\mu)/J&-1\\1&0\end{pmatrix}.
\tag{4}
\]

For \(D=\operatorname{diag}(1,q^{-1})\), direct multiplication gives

\[
T_{M,j}D=qDT_{A,j}.
\tag{5}
\]

For an ordered product of \(N\) sites,

\[
T_{M,N}\cdots T_{M,1}=q^N D(T_{A,N}\cdots T_{A,1})D^{-1}.
\tag{6}
\]

Because \(D\) is fixed and invertible for the stated parameter range, its contribution to the logarithmic norm is bounded independently of \(N\). Thus the largest forward-growth exponents obey

\[
\boxed{\lambda_M=\log q+\gamma_A.}
\tag{7}
\]

This sign convention is important. The pairing contribution \(\log q\) is negative for \(0<|\Delta|<|t|\). A convention that defines positive decay rates rather than forward growth must change signs consistently.

For the clean Anderson chain, \(\gamma_A=0\) inside its band \(|\mu|<2J\), and \(\gamma_A=\operatorname{arcosh}(|\mu|/(2J))\) outside. At \(|\mu|=2|t|\), \(\gamma_A=-\log q\), so Eq. (7) gives a zero Majorana exponent at the clean Kitaev transition. This supplies a limiting-case check of the sign and offset.

## 3. Weak-disorder benchmark

Let \(V_j=\sigma\xi_j\), where \(\xi_j\) is stationary, zero-mean, and unit variance. Let \(C_\ell=\langle\xi_0\xi_\ell\rangle\) and define the normalized spectral density

\[
S(Q)=\sum_{\ell=-\infty}^{\infty}C_\ell e^{-iQ\ell}.
\tag{8}
\]

At generic in-band energies, away from band edges and commensurability anomalies, the leading weak-disorder term is

\[
\gamma_A=\frac{\sigma^2S(2k)}{8J^2\sin^2 k}+o(\sigma^2),
\qquad \cos k=-\frac{\mu}{2J}.
\tag{9}
\]

For a unit-variance stationary Gaussian AR(1) process with lag-one correlation \(\rho\),

\[
C_\ell=\rho^{|\ell|},\qquad
S_\rho(Q)=\frac{1-\rho^2}{1+\rho^2-2\rho\cos Q}.
\tag{10}
\]

The \(S(2k)\) factor is the disorder spectral weight that backscatters a clean wave from \(k\) to \(-k\). The expression is an asymptotic leading-order formula, not a finite-disorder identity. Kappus–Wegner identified the band-centre anomaly [2], and Derrida–Gardner discuss additional rational-wave-number anomalies in the weak-disorder expansion [3]. Correlated-disorder localization and its spectral dependence are reviewed in [4].

## 4. Numerical design

The benchmark uses \(t=1\), \(\Delta=0.5\), and three wave numbers \(k/\pi\in\{0.655,0.677,0.760\}\). The corresponding chemical potentials are selected from \(\mu=-2J\cos k\). The seven unit-variance disorder ensembles are:

1. iid uniform (box);
2. iid Gaussian;
3. iid binary (\(\pm1\));
4. Gaussian AR(1), \(\rho=+0.5\);
5. Gaussian AR(1), \(\rho=+0.8\);
6. Gaussian AR(1), \(\rho=-0.5\);
7. Gaussian AR(1), \(\rho=-0.8\).

Each ensemble uses 64 deterministic seeds. The eight standard deviations are 0.025, 0.04, 0.055, 0.07, 0.085, 0.10, 0.12, and 0.14. Nested prefixes of lengths 4,096, 8,192, and 16,384 are used. The resulting raw dataset has \(7\times3\times8\times3\times64=32,256\) rows.

The Anderson equation is propagated as a two-component vector and renormalized at each step. The logarithmic norm increments estimate the largest Lyapunov exponent. The code uses an optional Numba acceleration kernel and a NumPy fallback. Both paths are tested against one another on small deterministic cases.

At each model/wave-number pair, the coefficient is estimated by fitting

\[
\gamma_A(\sigma)=c_2\sigma^2+c_4\sigma^4
\tag{11}
\]

using the seven disorder strengths through \(\sigma=0.12\). The quartic term accounts for finite-window curvature; the target is the fitted quadratic coefficient \(c_2\). A seed-level percentile bootstrap uses 2,000 resamples of the 64 seeds. Each resampled seed index is used jointly across the disorder-strength rows, preserving the paired realization design.

## 5. Results

At \(N=16,384\), the model-averaged fitted and theoretical coefficients are:

| Disorder ensemble | Mean fitted \(c_2\) | Mean Born \(c_2\) | Born inside interval |
|---|---:|---:|---:|
| Box iid | 0.27324 | 0.26670 | 3/3 |
| Gaussian iid | 0.26777 | 0.26670 | 3/3 |
| Binary iid | 0.27231 | 0.26670 | 3/3 |
| Gaussian AR(1), \(\rho=+0.5\) | 0.14056 | 0.13846 | 3/3 |
| Gaussian AR(1), \(\rho=+0.8\) | 0.05422 | 0.04961 | 2/3 |
| Gaussian AR(1), \(\rho=-0.5\) | 0.22495 | 0.21683 | 3/3 |
| Gaussian AR(1), \(\rho=-0.8\) | 0.08792 | 0.08886 | 3/3 |

The theoretical coefficient lies inside the seed-bootstrap 95% interval in 20 of 21 model/wave-number comparisons. The single nonconcordant case is Gaussian AR(1) with \(\rho=+0.8\) at \(k/\pi=0.655\): fitted \(c_2=0.03560\), bootstrap interval [0.03048, 0.04093], and Born coefficient 0.03025.

The interval-containment count is descriptive. It is not a p-value, a global 95% coverage guarantee, or a multiple-comparison-adjusted hypothesis test. The bootstrap quantifies variability across the selected seeds conditional on the finite length, fit window, and model. It does not include finite-size bias, asymptotic truncation error, or uncertainty from choosing the fit window.

The finite-size trend is consistent with improved agreement as length increases: the number of Born coefficients inside the corresponding seed-bootstrap intervals is 14/21 at length 4,096, 17/21 at length 8,192, and 20/21 at length 16,384. Mean absolute relative deviation of fitted from theoretical coefficients falls from approximately 13.1% to 7.1% to 4.0%, respectively. These are finite-size observations, not a proof of asymptotic convergence for every disorder ensemble.

## 6. Independent verification

The original Stage 20 driver was rerun from the preserved source. The generated raw ensemble, fit table, mapping audit, and Lyapunov summary reproduce the stored CSV values exactly at the serialized precision.

A second implementation independently generated the selected disorder profiles and used explicit Anderson transfer matrices with batched QR. It reproduced 4,032 selected raw observations with a maximum absolute difference of approximately \(4.86\times10^{-14}\). An independently written seed-bootstrap refit recovered the 20/21 interval-containment result and the same single nonconcordant comparison. The independent script is included under `audit/`.

The Majorana and Anderson transfer products were also checked against the exact product identity (6) on random finite profiles. This is a mathematical/implementation check, not an independent physical invariant: the two transfer problems are related by similarity.

## 7. Limitations and claim boundaries

- The model is a real, nearest-neighbour, spinless Kitaev chain with onsite disorder. The derivation does not cover complex pairing, spatially varying hopping/pairing, longer-range terms, or the singular case \(|t|=|\Delta|\).
- The implementation's analytical helper is explicitly restricted to \(|t|>|\Delta|>0\). The small-pairing limit is tested numerically; exactly zero pairing is outside that helper's declared domain.
- The Born formula is generic-energy and weak-disorder only. A finite set of heuristic commensurability flags cannot guarantee that every resonance effect is excluded.
- The 20/21 count is not a global test and must be interpreted as a descriptive finite-sample comparison.
- The Majorana–Anderson mapping and the leading Born expression are known results. No novel invariant, localization law, phase boundary, universality class, or material prediction is claimed.
- The full QALC software remains a finite-system model-Hamiltonian research prototype. Despite the historical project name, it is not an ab-initio DFT or Hartree–Fock code.

## 8. Reproducibility

From the repository root, install the dependencies and run:

```bash
python -m pip install -r requirements.txt
python test_qalc.py
python stage20_anderson_weak_disorder.py --output data/stage20 --length 16384 --seeds 64 --bootstrap 2000
python audit/independent_stage20_audit.py
```

The raw Stage 20 CSV, summary tables, profile audit, mapping audit, and figures are stored under `data/stage20/`. The exact environment used for the release-candidate audit is recorded in `TESTED_ENVIRONMENT.md` and the audit result JSON.

## References

1. S. S. Hegde and S. Vishveshwara, “Majorana wave-function oscillations, fermion parity switches, and disorder in Kitaev chains,” *Physical Review B* **94**, 115166 (2016), [doi:10.1103/PhysRevB.94.115166](https://doi.org/10.1103/PhysRevB.94.115166).
2. M. Kappus and F. Wegner, “Anomaly in the Band Centre of the One-Dimensional Anderson Model,” *Zeitschrift für Physik B* **45**, 15–21 (1981), [doi:10.1007/BF01294272](https://doi.org/10.1007/BF01294272).
3. B. Derrida and E. Gardner, “Lyapounov exponent of the one dimensional Anderson model: weak disorder expansions,” *Journal de Physique* **45**, 1283–1295 (1984), [doi:10.1051/jphys:019840045080128300](https://doi.org/10.1051/jphys:019840045080128300).
4. F. M. Izrailev, A. A. Krokhin, and N. M. Makarov, “Anomalous Localization in Low-Dimensional Systems with Correlated Disorder,” *Physics Reports* **512**, 125–254 (2012), [doi:10.1016/j.physrep.2011.11.002](https://doi.org/10.1016/j.physrep.2011.11.002).
