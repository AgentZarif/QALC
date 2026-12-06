# Independent 1D Kitaev-chain invariants

QALC 0.9.5 introduces two diagnostics in `qalc_kitaev_invariants.py` to cross-check the open-chain reflection diagnostic in `qalc_scattering.py`.

## 1. Periodic/antiperiodic Majorana Pfaffian switch

For each boundary condition, the routine builds the BdG matrix in the particle-first convention

\[
H_{\rm BdG}=\begin{pmatrix}h&\Delta\\-\Delta^*&-h^*\end{pmatrix},
\qquad C=\tau_x K.
\]

A unitary change to a Majorana basis gives a purely imaginary Hermitian single-particle matrix. Multiplication by \(-i\) produces a real antisymmetric matrix \(A\). The Pfaffian sign is evaluated by pivoted skew elimination while accumulating its logarithmic magnitude, avoiding direct multiplication of large pivots.

The diagnostic computes signs for a ring with periodic and antiperiodic boundary conditions. Their product is the parity-switch index: \(-1\) denotes opposite ground-state fermion-parity signs, and \(+1\) denotes equal signs. The seam hopping and oriented pair bond both receive the boundary phase. If either Pfaffian is numerically singular, the result is `None`/`UNDEFINED`.

The individual Pfaffian signs depend on the orientation of the Majorana basis; their product under the common basis convention is the reported switch. This is a finite-ring construction and requires real, nonzero nearest-neighbour p-wave pairing in this implementation.

## 2. Signed zero-energy Majorana recurrence

For a real pairing amplitude, one zero-energy Majorana sector obeys

\[
(|t|+|\Delta|)\psi_{j+1}+(\mu-V_j)\psi_j+(|t|-|\Delta|)\psi_{j-1}=0.
\]

The associated transfer matrix is

\[
T_j=\begin{pmatrix}
-(\mu-V_j)/(|t|+|\Delta|)&-(|t|-|\Delta|)/(|t|+|\Delta|)\\
1&0
\end{pmatrix}.
\]

A QR-stabilized product estimates its two Lyapunov exponents. In the clean gapped chain, both exponents are negative in the topological regime \(|\mu|<2|t|\), whereas the largest exponent is positive in the trivial regime. A largest exponent near zero is not assigned an index. The method is singular at \(|t|=|\Delta|\) in this recurrence representation; this is a representation limitation, not a physical phase transition.

The recurrence uses one Majorana sector and is distinct from the four-dimensional BdG transfer matrix already provided for strips. It estimates exponents on a finite supplied disorder sequence, so convergence must be checked with increasing sequence length.

## 3. Stage 15 cross-validation

Stage 15 compares:

- open-chain two-terminal reflection parity;
- periodic/antiperiodic real-space Pfaffian parity switch;
- the signed zero-energy Majorana recurrence index.

For each seed and disorder amplitude, all three use exactly the same prefix of one generated onsite-disorder sequence. The open and ring geometries necessarily differ at the boundary, as required by the independent definitions. The audit reports undefined values, pairwise agreements, three-way agreements, and stability across lengths. It does not fill missing values or force agreement.

## Scope

The new routines cover a one-dimensional, spinless, nearest-neighbour Kitaev chain with real, nonzero pairing and onsite scalar disorder. No generic multichannel class-D invariant, disordered thermodynamic phase diagram, critical exponent, two-dimensional Chern invariant, or bulk-boundary theorem is claimed.
