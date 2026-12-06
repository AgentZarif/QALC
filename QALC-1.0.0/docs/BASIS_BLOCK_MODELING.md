# Site/internal basis and block Hamiltonians (0.8.2)

## Why an explicit basis is needed

A graph site is not always a single quantum state. A physical site may carry multiple orbitals, spin states, or another finite internal degree of freedom. Encoding these in hand-written integer offsets is error-prone and makes independently developed model terms difficult to combine.

QALC 0.8.2 introduces `SiteBasis`, which defines the internal states attached to each geometry site and fixes a transparent site-major ordering:

\[
\operatorname{index}(i, a)=i d+a,\qquad d=N_{\mathrm{internal}}.
\]

The mapping is available through `basis.index(site, state)`, `basis.decode(index)`, and `basis.indices_for_site(site)`.

## Spin and orbital bases

```python
from qalc_basis import spinful_basis, orbital_spin_basis

spin_basis = spinful_basis(n_sites=10)  # up, down at each site
orbital_basis = orbital_spin_basis(10, ("s", "px", "py"))
```

`orbital_spin_basis` creates two spin states for every named orbital at every site. The spin-pair declaration is explicit in the basis, rather than inferred from the spelling or order of labels.

## Spin operators

```python
from qalc_basis import spinful_basis, spin_operator

basis = spinful_basis(4)
Sx = spin_operator(basis, "x", hbar=1.0)
Sy = spin_operator(basis, "y", hbar=1.0)
Sz = spin_operator(basis, "z", hbar=1.0)
```

The convention is \(S_a=\hbar\sigma_a/2\). For bases containing multiple declared orbital spin pairs, the returned operator is the sum over sites and orbitals, without cross-orbital mixing. The implementation is tested for Hermiticity and

\[
[S_x,S_y]=i\hbar S_z.
\]

These are one-particle internal-space operators; no many-body spin algebra or interaction term is implied.

## Block onsite and hopping terms

For `d` internal states per site, each onsite block is a `d × d` matrix. Each oriented graph edge `(i, j)` may carry a hopping block `T_ij`, and QALC inserts its Hermitian conjugate on the reverse edge:

\[
H_{ii}=V_i,\qquad H_{ij}=T_{ij},\qquad H_{ji}=T_{ij}^{\dagger}.
\]

```python
import numpy as np
from qalc_basis import spinful_basis
from qalc_modeling import chain_geometry, block_graph_hamiltonian

geometry = chain_geometry(8)
basis = spinful_basis(8)
onsite = np.diag([0.15, -0.15])  # a simple z-directed local splitting
hopping = -0.7 * np.eye(2)
model = block_graph_hamiltonian(
    geometry,
    basis,
    onsite_blocks=onsite,
    hopping_blocks=hopping,
    name="spinful chain",
)

report = model.validate()
if not report.valid:
    raise RuntimeError(report.to_dict())
print(model.eigenpairs(k=6).eigenvalues)
```

`onsite_blocks` accepts either one matrix repeated at every site or an array of shape `(n_sites, d, d)`. `hopping_blocks` accepts one matrix repeated on every edge or an array of shape `(n_edges, d, d)`, following `geometry.edges` ordering and orientation. The matrix builder inserts conjugate-transpose reverse blocks.

## Scope and limitations

- Basis ordering is site-major and uniform across sites.
- The geometry remains a finite simple graph without parallel bonds or self-loops.
- `block_graph_hamiltonian` constructs a one-particle Hamiltonian only.
- Spin operators are observables; they are not automatically added to the Hamiltonian.
- Spin-orbit coupling, Zeeman coupling, orbital magnetic coupling, and pairing need separately derived term factories and appropriate tests before use in a research calculation.
- Nambu/BdG doubling, many-body Fock-space bases, electron-electron interactions, and ab-initio basis import are not implemented by this milestone.

The test suite includes exact small-system spinful-chain and orbital-mixing spectra. These validate index ordering and matrix assembly; they do not constitute a new physical result.
