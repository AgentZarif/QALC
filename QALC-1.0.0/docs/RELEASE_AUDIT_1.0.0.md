# QALC 1.0.0 — release audit

**Status:** Stable versioned software release. Scientific claims remain limited to reproducibility and validation of the documented finite-system models.  
**Audited baseline:** QALC 0.10.0 source archive and Stage 20 artifacts.  
**Scope:** software correctness and reproducibility of the documented finite-system models; no claim of a new physical discovery.

## Executive result

The 0.10.0 source and Stage 20 results were inspected, independently checked, and prepared as a cleaner GitHub repository. The exact Kitaev–Anderson similarity relation is mathematically correct within the stated real nearest-neighbour parameter domain. The complete Stage 20 run regenerates the stored CSV outputs exactly at serialized precision. A separate transfer-matrix/QR implementation reproduces 4,032 selected raw observations to a maximum absolute difference of approximately `4.86e-14`. An independent seed-bootstrap refit recovers the reported 20/21 interval-containment count.

The important scientific qualification is that the transfer-matrix mapping and weak-disorder Born/Thouless expression are established results. Hegde and Vishveshwara (2016) explicitly derive the Majorana-to-normal transfer-matrix similarity transformation and Lyapunov-exponent decomposition. QALC does not claim novelty for this mapping or the Born coefficient.

## Gate 1 — mathematical correctness

**Result: PASS within the declared domain.**

For the real zero-energy recurrence

\[
(|t|+|\Delta|)\psi_{j+1}+(\mu-V_j)\psi_j+(|t|-|\Delta|)\psi_{j-1}=0,
\]

define `a=|t|+|Delta|`, `b=|t|-|Delta|`, `q=sqrt(b/a)`, and `J=sqrt(ab)`. The substitution `psi_j=q^j phi_j` gives

\[
J(\phi_{j+1}+\phi_{j-1})+(\mu-V_j)\phi_j=0.
\]

The Anderson identification is `E=-mu`, `U_j=-V_j`. With `D=diag(1,q^-1)`, the transfer matrices obey `T_M,j D = q D T_A,j`; for a product of `N` sites, `T_M^(N)=q^N D T_A^(N) D^-1`. Since `D` is fixed and invertible for `0<q<1`, the largest forward-growth exponents satisfy

\[
\lambda_M=\log q+\gamma_A.
\]

Independent algebra and numerical checks verified the one-step identity to `4.44e-16` and the random finite-product identity to `2.22e-16`. The clean-chain analytic limit gives zero Majorana exponent at `|mu|=2|t|`, as expected. Additional regression tests cover random finite products, the small-pairing limit, and the clean transition.

**Domain restrictions:** real nearest-neighbour hopping and pairing; `|t|>|Delta|>0`; one zero-energy Majorana sector. Complex pairing, spatially varying hopping/pairing, longer-range terms, and `|t|=|Delta|` are not covered by this reduction helper. The exact zero-pairing point is outside the helper's declared domain, although the small-pairing limit is tested.

## Gate 2 — numerical correctness

**Result: PASS for the preserved Stage 20 benchmark and tested environment.**

- The Stage 20 driver was rerun from the extracted source.
- The generated raw ensemble, fit table, mapping audit, and Lyapunov summary matched the stored CSVs exactly at serialized precision.
- An independent implementation explicitly constructed the Anderson transfer matrix and used batched QR. It independently regenerated the selected disorder profiles and reproduced 4,032 observations with maximum absolute difference `4.86e-14`.
- The exact transfer-product similarity relation was independently checked on random finite profiles.
- Clean in-band and out-of-band exponent limits and the clean transition were checked analytically.
- The full regression suite and isolated wheel smoke test were run on Python 3.13.5 in the current Linux environment.

The mapping audit's maximum finite-length exponent discrepancy is `2.4975e-4`. This is retained as a finite-length residual; the two transfer problems are related by a similarity transformation, so agreement is an implementation check rather than an independent physical invariant.

## Gate 3 — statistical validity

**Result: PASS with explicit interpretation limits.**

The raw Stage 20 dataset has 32,256 rows, 32,256 unique sample keys, no duplicate keys, and no missing numerical observations. Its design is `7 models × 3 wave numbers × 8 disorder amplitudes × 3 lengths × 64 seeds`. The AR(1) `rho` field is intentionally blank for iid ensembles and populated for correlated ensembles.

The fit is `gamma_A = c2 sigma^2 + c4 sigma^4` over the seven amplitudes through `sigma=0.12`. The bootstrap resamples 64 seeds with 2,000 percentile-bootstrap draws, preserving the paired seed structure across sigma values. An independent refit reproduces all 21 fitted coefficients and interval bounds to floating-point precision and recovers 20/21 Born coefficients inside the corresponding seed-bootstrap 95% intervals.

Finite-size trend in interval containment:

| Length | Born coefficients inside seed-bootstrap intervals |
|---:|---:|
| 4,096 | 14/21 |
| 8,192 | 17/21 |
| 16,384 | 20/21 |

The one nonconcordant comparison at the longest length is Gaussian AR(1), `rho=+0.8`, `k/pi=0.655`: fitted `c2=0.03560`, interval `[0.03048, 0.04093]`, Born `c2=0.03025`.

**Statistical caution:** the 20/21 count is descriptive across 21 comparisons. It is not a p-value, a global 95% coverage guarantee, or a multiple-comparison-adjusted test. Bootstrap intervals quantify seed variability conditional on the selected finite length, fit window, and model. They do not include finite-size bias, model misspecification, or asymptotic truncation error. The nonconcordant case is preserved, not tuned away.

## Gate 4 — software reliability

**Result: PASS in the tested environment; cross-platform CI remains pending.**

- Original 0.10.0 source suite: 281 tests passed, 53 subtests passed.
- Release-candidate suite adds three explicit mathematical regression tests.
- Full Stage 20 regeneration and independent audit scripts are included.
- A wheel was built from the extracted source and installed into an isolated target; imports and the Anderson-reduction/Stage 20 smoke test passed.
- The public repository excludes generated `build/`, `__pycache__/`, `.pytest_cache/`, `.egg-info/`, historical machine-local `reports/` logs, and the obsolete original build prompt.
- GitHub Actions CI is configured for Python 3.10–3.13. Those hosted matrix jobs have not yet run; local verification was performed on Python 3.13.5 only.

The source archive and original ZIP were integrity-checked. The release-candidate ZIP is re-tested after extraction. This audit does not claim that every optional dependency combination or operating system has been tested.

## Gate 5 — scientific defensibility

**Result: PASS as a reproducibility/software note; no novelty claim.**

The included technical note explains the model, exact transformation, transfer-matrix identity, Lyapunov offset, Born coefficient, numerical protocol, bootstrap design, results, limitations, and references. It explicitly identifies the mapping and weak-disorder result as established prior art. The key direct prior-art reference is:

- S. S. Hegde and S. Vishveshwara, “Majorana wave-function oscillations, fermion parity switches, and disorder in Kitaev chains,” *Phys. Rev. B* **94**, 115166 (2016), DOI `10.1103/PhysRevB.94.115166`.

The Stage 20 benchmark should be described as an independently reproduced computational validation across selected disorder ensembles. It should not be presented as a new invariant, a new localization law, a universal critical point, or a first-in-literature result. The included manuscript-style note is a technical reproducibility note, not a submitted or peer-reviewed paper. Any journal submission requires the authors' own final literature review, interpretation, authorship decisions, and editorial review.

## Post-publication verification

1. The GitHub Actions Python 3.10–3.13 matrix is configured but has not yet run on GitHub; hosted cross-version CI is still pending.
2. The local test, archive, wheel, Stage 20 rerun, and independent audit results are recorded above.
3. Any issue found by hosted CI or downstream users should be fixed in a patch release with the relevant gates rerun.

## Files deliberately excluded from the public repository

- `docs/ORIGINAL_BUILD_SPEC.txt`: obsolete internal planning/build prompt, not end-user documentation.
- `reports/`: historical local build/test logs containing machine-specific paths and environment noise. The final audit summary is retained here instead.
- Generated build directories, bytecode, pytest caches, and setuptools egg metadata.

These excluded historical records are supplied separately in the audit supplement, not mixed into the source repository.


## Versioning note

The 1.0.0 version is the public stable software release identifier. It does not imply that every operating system, optional-dependency combination, or Python version has been tested; hosted CI is explicitly pending. The software maturity classifier remains Beta because this is a research prototype with a deliberately bounded scientific and API scope.
