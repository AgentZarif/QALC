# Physical one-particle operator terms (0.8.3)

QALC 0.8.3 introduces `qalc_physics.py`. It provides reusable operator terms that act on `SiteBasis` models and can be added to a `Hamiltonian` or used in `block_graph_hamiltonian` workflows. The implementations are finite one-particle tight-binding terms; they do not provide a continuum discretizer, an interacting many-body solver, or a materials-specific parameterization.

## Zeeman coupling

For an electron, the convention is

\[
H_Z = \frac{g\mu_B}{2}\,\mathbf B\cdot\boldsymbol\sigma.
\]

`zeeman_term(basis, magnetic_field, g_factor=2.0, bohr_magneton=...)` applies the same field to every declared `(up, down)` spin pair. The default Bohr magneton is in eV/T, and the default magnetic-field convention is tesla. The sign is the electron-energy convention for the negative electron magnetic moment. A different particle or sign convention must be represented by an explicitly signed effective coupling, not assumed silently.

For orbital×spin bases, the local Zeeman block is repeated independently for each declared spin pair. It does not mix different orbitals.

## Rashba coupling

For each stored oriented planar link \(i\to j\), let \(\hat{\mathbf d}_{ij}=(d_x,d_y)\) be the normalized displacement. QALC inserts

\[
T_{ij}^{(R)}=i\lambda_R(\sigma_x d_y-\sigma_y d_x),
\qquad H_{ji}=H_{ij}^{\dagger}.
\]

The coupling \(\lambda_R\) has energy units. Reversing the stored edge reverses the directed block, as required by Hermiticity. The current implementation requires two-dimensional planar geometry and applies the same coupling to every declared local spin pair.

## Intrinsic spin-orbit coupling

For explicitly supplied oriented-link chirality \(\nu_{ij}=\pm1\), QALC inserts

\[
T_{ij}^{(SO)}=i\lambda_{SO}\nu_{ij}\sigma_z.
\]

Use this for a correctly classified set of links, such as second-neighbour links in a Kane–Mele-type model. The graph alone generally does not encode the intermediate path needed to determine \(\nu_{ij}\). Therefore `intrinsic_soc_term` requires one explicit ±1 chirality per stored geometry edge and does not guess it. The reverse hopping is inserted as the adjoint.

## Peierls substitution

For particle charge \(q\), the implemented link convention is

\[
H_{ij}=T_{ij}\exp\!\left[-\frac{iq}{\hbar}
\int_{\mathbf r_i}^{\mathbf r_j}\mathbf A\cdot d\boldsymbol\ell\right].
\]

The charge is signed; the default is the electron charge \(q=-e\). The line integral follows the stored edge orientation. Straight-link integrals are approximated by Gauss–Legendre quadrature (`quadrature_order`, default 8). `symmetric_gauge_vector_potential(B)` supplies \(\mathbf A=\tfrac12\mathbf B\times\mathbf r\) for a constant magnetic field.

With the default SI charge and \(\hbar\), coordinates must be in metres and vector-potential values in T·m. The phase is dimensionless and can multiply hopping blocks whose energy values are in eV. If the geometry uses lattice units, the user must convert the field/vector potential and the constants consistently or supply a self-consistent rescaled `charge` and `hbar`.

The gauge-covariance convention is

\[
\mathbf A' = \mathbf A+\nabla\chi,\qquad
U_{ii}=e^{iq\chi(\mathbf r_i)/\hbar},\qquad
H[\mathbf A']=U H[\mathbf A]U^\dagger.
\]

The validation suite checks this relation for an analytically integrable pure gauge and checks the loop phase around a square plaquette against the uniform magnetic flux.

## Important limitations

- Intrinsic-SOC path chirality is a model input, not inferred automatically.
- Rashba coupling is currently restricted to planar 2D graph embeddings.
- Peierls links use straight segments between embedded sites; curved paths or orbital magnetic moments require additional model terms.
- The new functions are library APIs, not new `/simulate` HTTP API models.
- No BdG/Nambu pairing, many-body interaction solver, self-consistent field method, or DFT engine is included in this release.

## Example

Run `python examples/physical_operators_quickstart.py` from the project root. The example builds a spinful square lattice, adds nearest-neighbour hopping, Rashba coupling, a Zeeman term, and a Peierls phase. The model is a transparent toy Hamiltonian, not a fit to a specific material.
