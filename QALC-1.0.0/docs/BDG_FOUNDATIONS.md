# BdG and Nambu foundations in QALC 0.8.6

## Scope

QALC implements finite-dimensional Bogoliubov–de Gennes (BdG) matrix construction. The module covers (1) spinless antisymmetric pairing and Kitaev-chain benchmarks, and (2) basis-aware static spin-singlet and spin-triplet pairing for `qalc_basis.SiteBasis`. Pair amplitudes are supplied externally. This is not a self-consistent superconducting solver and does not include Coulomb interactions, anomalous self-energy iteration, disorder ensembles, electromagnetic response, or an interacting many-body solver.

## Exact Nambu convention

For an electron single-particle basis of dimension `N`, the particle-first Nambu ordering is

\[
\Psi=(c_0,\ldots,c_{N-1},c_0^\dagger,\ldots,c_{N-1}^\dagger)^T.
\]

For Hermitian `h` and an antisymmetric pairing matrix `Delta`,

\[
\Delta^T=-\Delta,\qquad
\mathcal H_{\rm BdG}=\begin{pmatrix}h-\mu I&\Delta\\-\Delta^*&-(h-\mu I)^*\end{pmatrix}.
\]

In this convention the lower-left block equals `Delta†`, and the BdG matrix is Hermitian. The particle-hole operator is

\[
\mathcal C=\tau_x K,\quad \tau_x=\begin{pmatrix}0&I\\I&0\end{pmatrix},\quad
\tau_x\mathcal H_{\rm BdG}^*\tau_x=-\mathcal H_{\rm BdG}.
\]

`NambuBasis.from_site_basis(basis)` maps any `SiteBasis` dimension into the particle/hole ordering. `site_basis_bdg_hamiltonian` checks that the normal and pairing matrices match the electron basis dimension before assembly.

## Spin basis and singlet pairing

The basis remains site-major:

\[
\operatorname{index}(i,\alpha)=i n_{\rm internal}+\alpha.
\]

Spin is never inferred from an internal label. Pairing constructors require explicit `SiteBasis.spin_pairs`, each an ordered `(up, down)` pair.

The singlet spin matrix is

\[
i\sigma_y=\begin{pmatrix}0&1\\-1&0\end{pmatrix},
\]

which is antisymmetric in spin. `onsite_spin_singlet_pairing` writes `Delta[i_up,i_down]=d_i` and its negative transpose for each declared pair. Its amplitude may be one complex scalar or one complex value per geometry site. For an orbital×spin basis, each declared orbital spin pair is treated independently; the builder does not invent inter-orbital pairing.

`bond_spin_singlet_pairing` combines the antisymmetric spin matrix with a spatially even bond amplitude: reversing the bond leaves the spatial scalar unchanged. Bond input edges are validated and duplicate undirected edges are rejected.

## Spin-triplet pairing

QALC uses the explicit convention

\[
\Delta_{\rm spin}=(\mathbf d\cdot\boldsymbol\sigma)i\sigma_y
=\begin{pmatrix}-d_x+i d_y&d_z\\d_z&d_x+i d_y\end{pmatrix}.
\]

This spin matrix is symmetric. Fermionic antisymmetry therefore requires an antisymmetric spatial factor. `bond_spin_triplet_pairing` implements that by taking an oriented bond `(i,j)` and setting the reverse bond to the negative amplitude. The caller supplies the three complex components of `d_vector`; QALC does not infer a triplet orientation from geometry. Onsite triplet pairing is deliberately not provided by this constructor because a symmetric spin matrix needs an antisymmetric non-spin degree of freedom, such as odd spatial parity or orbital antisymmetry.

## Time-reversal checks in Nambu space

For a fully spin-paired electron basis, `bdg_time_reversal_unitary` constructs the particle-first Nambu representation

\[
U_{\rm BdG}=\operatorname{diag}(U_e,U_e^*),\qquad \mathcal T=U_{\rm BdG}K,
\]

where the electron-space operator follows `qalc_symmetry.spinful_time_reversal_unitary`. `bdg_time_reversal_residual` measures the relative residual of

\[
U_{\rm BdG}\mathcal H_{\rm BdG}^*U_{\rm BdG}^\dagger=\mathcal H_{\rm BdG}.
\]

The supplied tests include a real singlet control that preserves time reversal, a real triplet `d`-vector control that breaks it, and an imaginary triplet control that preserves it under this convention. A complex order-parameter phase can affect this check; users must state the gauge and physical time-reversal action relevant to their model. The residual is a numerical matrix diagnostic, not an automatic symmetry classification.

## Spinless Kitaev-chain reference

The finite chain uses onsite energy `-mu`, real nearest-neighbour hopping `-t`, and oriented p-wave pairing

\[
\Delta_{j,j+1}=+\Delta,\qquad \Delta_{j+1,j}=-\Delta.
\]

The Bloch matrix is

\[
\mathcal H(k)=\begin{pmatrix}\xi_k&2i\Delta\sin k\\-2i\Delta^*\sin k&-\xi_k\end{pmatrix},\quad
\xi_k=-2t\cos k-\mu,
\]

with

\[
E_\pm(k)=\pm\sqrt{\xi_k^2+4|\Delta|^2\sin^2 k}.
\]

For nonzero pairing and nonzero real hopping, the infinite uniform chain is in its topological parameter region when `abs(mu) < 2*abs(t)`. This is the familiar Kitaev-chain criterion, not a general topological invariant for arbitrary QALC models.

## Edge-mode diagnostics and caveats

`majorana_edge_diagnostics` reports finite-matrix eigenvalues near zero and normalized probability weight on end sites. It checks Hermiticity and particle-hole symmetry before reporting. A finite chain may exhibit a nonzero exponentially small splitting. Boundary weight alone does not prove protected Majorana physics; a stronger study needs bulk-gap tracking, finite-size scaling, a suitable bulk invariant, and perturbation tests.

## Reproducible checks

```bash
python -m unittest -v test_bdg
python test_qalc.py
python bdg_validation.py
python spinful_bdg_validation.py
```

These are software and model-validation checks, not new mathematical or physical discoveries.
