# Exact Kitaev-to-Anderson reduction: derivation, conventions, and prior art

## Model and recurrence

For a real, nearest-neighbour, spinless Kitaev chain with uniform hopping `t`, real pairing `Delta`, chemical potential `mu`, and site potential `V_j`, one zero-energy Majorana sector obeys

\[
 a\psi_{j+1}+ (\mu-V_j)\psi_j+b\psi_{j-1}=0,
 \qquad a=|t|+|\Delta|,\quad b=|t|-|\Delta|.
\]

This note restricts the similarity reduction to `|t| > |Delta| > 0`. The recurrence and the associated transfer matrix use the forward-growth convention. The other Majorana sector exchanges the roles of the two pairing signs; the present implementation uses the sector above and documents its convention in `qalc_kitaev_invariants.py`.

## Similarity transformation

Set

\[
q=\sqrt{\frac ba},\qquad J=\sqrt{ab}=\sqrt{t^2-\Delta^2},
\qquad \psi_j=q^j\phi_j.
\]

Then `a q = b/q = J`, and substitution gives

\[
J(\phi_{j+1}+\phi_{j-1})+(\mu-V_j)\phi_j=0.
\]

In the conventional Anderson form

\[
J(\phi_{j+1}+\phi_{j-1})+U_j\phi_j=E\phi_j,
\]

the identification is `E = -mu` and `U_j = -V_j`. The signs matter: changing both `E` and `U_j` consistently leaves the recurrence unchanged, but changing only one does not.

The transfer matrices are

\[
T_{M,j}=\begin{pmatrix}(V_j-\mu)/a&-b/a\\1&0\end{pmatrix},
\qquad
T_{A,j}=\begin{pmatrix}(V_j-\mu)/J&-1\\1&0\end{pmatrix}.
\]

With `D = diag(1,q^{-1})`, direct multiplication gives

\[
T_{M,j}D=qDT_{A,j}.
\]

For an ordered product of `N` sites this implies

\[
T_{M,N}\cdots T_{M,1}=q^N D(T_{A,N}\cdots T_{A,1})D^{-1}.
\]

Since `D` is fixed and invertible for `0<q<1`, its condition-number contribution to the logarithmic norm is bounded independently of `N`. Dividing by `N` and taking the infinite-length limit yields

\[
\boxed{\lambda_M=\log q+\gamma_A.}
\]

Here both exponents are defined using the largest forward-growth Lyapunov exponent of the corresponding transfer product. If one instead defines a positive decay rate for a decaying wavefunction, the sign convention must be changed consistently. The offset is negative for `0<|Delta|<|t|`.

For the clean chain, `gamma_A=0` inside the Anderson band `|mu|<2J`, while outside the band

\[
\gamma_A=\operatorname{arcosh}\left(\frac{|\mu|}{2J}\right).
\]

At `|mu|=2|t|`, `gamma_A=-log(q)`, so `lambda_M=0`, reproducing the clean Kitaev-chain phase boundary. This is a useful sign and normalization check.

## Generic-energy weak-disorder term

For `V_j=sigma xi_j`, with zero mean, unit variance and stationary covariance `C_l`, define the normalized spectral density

\[
S(Q)=\sum_{\ell=-\infty}^{\infty}C_\ell e^{-iQ\ell}.
\]

At generic in-band energies, away from band edges and commensurability anomalies, the leading weak-disorder result is

\[
\gamma_A=\frac{\sigma^2 S(2k)}{8J^2\sin^2 k}+o(\sigma^2),
\qquad \cos k=-\frac{\mu}{2J}.
\]

For a unit-variance stationary Gaussian AR(1) process, `C_l=rho^|l|` and

\[
S_\rho(Q)=\frac{1-\rho^2}{1+\rho^2-2\rho\cos Q}.
\]

The `2k` argument is the backscattering wave number. The result is asymptotic in weak disorder and is not a finite-disorder formula.

## Prior art and novelty boundary

The similarity transformation and additive separation of the Majorana Lyapunov exponent into a superconducting contribution and a normal-state localization contribution are established prior art. Hegde and Vishveshwara explicitly present the Majorana transfer-matrix similarity transformation and the decomposition `gamma = gamma_S + gamma_N` in *Physical Review B* 94, 115166 (2016), Eqs. (6)–(17), DOI: [10.1103/PhysRevB.94.115166](https://doi.org/10.1103/PhysRevB.94.115166). Their notation sets the hopping scale to one; restoring units gives the effective Anderson hopping `J=sqrt(t^2-Delta^2)` used here.

The weak-disorder Anderson expansion and its band-centre/rational-wave-number anomalies are also established: Kappus–Wegner (1981), Derrida–Gardner (1984), and Izrailev–Krokhin–Makarov (2012). The Stage 20 calculations are therefore a computational implementation and selected numerical benchmark of known theory. No claim is made that the mapping, Born coefficient, disorder-correlation mechanism, or associated topological transition is new.

## Numerical finite-length caveat

The finite-length exponents obtained from independently normalized transfer products need not satisfy the infinite-length offset exactly at each finite `N`: the fixed similarity matrix contributes endpoint/conditioning terms bounded in `N`, which vanish after division by `N`. The code records the finite-length residual; it does not overwrite it with zero. The Stage 20 maximum recorded residual is `2.4975e-4` for its selected mapping-audit subset.

## Domain restrictions

- Real nearest-neighbour hopping and pairing.
- `|t| > |Delta| > 0` for the implemented reduction helper.
- A single zero-energy Majorana recurrence sector.
- No claim for complex pairing, spatially varying hopping/pairing, longer-range terms, or `|t|=|Delta|`.
- The Born formula is only a generic-energy weak-disorder approximation. QALC flags exact band centre, band edges, and selected low-denominator rational wave numbers; the heuristic flag cannot guarantee absence of every resonance effect.
