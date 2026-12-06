# Quasi-1D transfer-matrix localization (Stage 12)

## Model and block convention

Stage 12 studies the spinless square-lattice chiral `p_x + i p_y` BdG model on a strip that is open in the transverse coordinate `y` and long in the longitudinal coordinate `x`. The Nambu basis is grouped column by column as

`(c[x,0], ..., c[x,M-1], c†[x,0], ..., c†[x,M-1])`,

where `M` is the transverse width. The finite strip Hamiltonian is block tridiagonal:

\[
H_{x,x}=A_x,\qquad H_{x,x+1}=B,\qquad H_{x+1,x}=B^\dagger.
\]

The intra-column block is

\[
A_x=\begin{pmatrix}h_y(x)&\Delta_y\\-\Delta_y^*&-h_y(x)^*\end{pmatrix},
\]

where `h_y(x)` has onsite entries `-mu + V[x,y]` and transverse hopping `-t`, while the oriented transverse pairing satisfies `Delta_y[y,y+1] = i Delta` and antisymmetry. The longitudinal block is

\[
B=\begin{pmatrix}-t I_M&\Delta I_M\\-\Delta^* I_M&t I_M\end{pmatrix}.
\]

This is the same oriented-bond convention as `qalc_superconducting_topology.chiral_pwave_square_lattice`.

## Transfer matrix and Lyapunov exponents

At real energy `E`, the block Schrödinger equation is

\[
B\psi_{x+1}+A_x\psi_x+B^\dagger\psi_{x-1}=E\psi_x.
\]

When `B` is invertible,

\[
\begin{pmatrix}\psi_{x+1}\\\psi_x\end{pmatrix}
=\underbrace{\begin{pmatrix}-B^{-1}(A_x-EI)&-B^{-1}B^\dagger\\I&0\end{pmatrix}}_{T_x}
\begin{pmatrix}\psi_x\\\psi_{x-1}\end{pmatrix}.
\]

The implementation solves linear systems involving `B` rather than explicitly calculating its inverse. A QR factorization is performed after every longitudinal slice, and the logarithms of the absolute diagonal entries of `R` are accumulated. This stabilizes the product and estimates the Lyapunov spectrum.

For a zero-energy class-D calculation, Hermiticity gives paired positive and negative Lyapunov exponents in the long-strip limit. The smallest positive exponent `gamma_min` defines the quasi-1D localization length

\[
\xi_M=1/\gamma_{\min},\qquad \Lambda_M=\xi_M/M.
\]

The code reports the full exponent list, positive-exponent count, `xi_M`, normalized `Lambda_M`, and the finite-run exponent-pairing residual.

## Numerical safeguards and representation restriction

The chosen block representation has `det(B)` proportional to `(|Delta|^2 - t^2)^M`. Thus it is singular when `|t|=|Delta|`; QALC rejects this case explicitly. This is a limitation of this transfer-matrix representation, not a physical phase boundary. The implementation also rejects non-finite inputs, invalid disorder profiles, profiles with amplitudes exceeding the declared disorder half-width, and ill-conditioned longitudinal blocks.

An explicit disorder profile can be supplied to make finite sequences reproducible. The Stage 12 sweep uses one base random field per seed, then takes transverse prefixes and scales it by `W`. This creates a matched-seed design across widths and disorder amplitudes.

## Validation

The finite column-block construction is tested against a direct reordering of the existing finite 2D BdG Hamiltonian, both clean and disordered. The width-one strip at `mu=0`, `t=1`, and real `Delta=0.5` reduces to the Kitaev chain. Its exact zero-energy decay factor is

\[
|r|=\sqrt{\frac{t-|\Delta|}{t+|\Delta|}},\qquad
\gamma=-\log|r|=\frac12\log\frac{t+|\Delta|}{t-|\Delta|}=\frac12\log 3.
\]

The measured Lyapunov exponent agrees with this value to approximately `1.1e-15` in the included reference run.

## Interpretation limits

This is a quasi-1D, finite-transverse-width localization calculation at a selected energy. The normalized localization length is a useful input to a later width-scaling analysis, but a finite set of widths and disorder samples does not establish a 2D thermodynamic mobility gap, critical disorder, critical exponent, or universality class. IPR, spectral gap, Bott index, and transfer-matrix localization length are complementary diagnostics and should not be substituted for one another.


## Stage 12 demonstration and convergence probe

The included driver evaluates 60 main realizations (`M=1,2,3,4`, `W=0,0.5,1,1.5,2`, three seeds) with 1,500 production slices and 200 burn-in slices. A separate 27-run probe focuses on width `M=4`, `W=0,0.5,1`, three seeds, and production lengths 1,500, 3,000, and 6,000. At `mu=-1.5`, the clean width-four strip has a very small sampled positive-energy band minimum (about `0.0155` on a 4,001-point momentum mesh). The long localization length and sizeable ensemble spread in this width therefore need particular caution. The probe is a convergence diagnostic, not evidence of a 2D transition.
