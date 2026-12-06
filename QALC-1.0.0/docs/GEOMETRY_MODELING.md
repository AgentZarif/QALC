# Geometry and graph model building (0.8.1; extended in 0.8.2)

## Scope

`qalc_modeling.py` introduces a finite-geometry layer and a deliberately small single-orbital tight-binding constructor. Geometry, Hamiltonian assembly, and numerical solution remain separate objects:

1. `GraphGeometry` stores site coordinates and oriented edge records.
2. `onsite_term` and `hopping_term` produce reusable `HamiltonianTerm` contributions.
3. `graph_hamiltonian` composes the two standard contributions into a `Hamiltonian` from `qalc_hamiltonian.py`.
4. `coordinate_operators` returns sparse diagonal position operators for the embedded geometry.

The original `graph_hamiltonian` helper supports one basis state per site. QALC 0.8.2 adds basis-aware block construction for spin and orbital internal states; see [Basis and block Hamiltonians](BASIS_BLOCK_MODELING.md). Nambu particle-hole doubling, interactions, and continuum discretizations are not implemented.

## Geometry constructors

```python
from qalc_modeling import chain_geometry, rectangular_lattice

chain = chain_geometry(20, spacing=1.0, periodic=False)
square = rectangular_lattice((8, 6), spacing=(1.0, 1.0))
cubic = rectangular_lattice((4, 4, 4), periodic=(True, True, True))
```

The rectangular constructor supports one, two, or three spatial dimensions and positive integer extents. `spacing` is either one positive scalar or one positive value per spatial axis. `periodic` is either one Boolean applied to every axis or one Boolean per axis.

A periodic axis must have at least three sites. The current geometry is a finite simple graph: self-loops and parallel edges are rejected. This restriction avoids silently collapsing physically distinct repeated bonds in two-site rings or very small periodic cells. Supporting multigraphs and explicit bond images is a future extension.

`GraphGeometry` validates finite coordinates, edge index types and ranges, and duplicate undirected links. Edge orientation is retained because it establishes the sign convention for complex link amplitudes. Access to `positions`, `edges`, and `edge_vectors` returns independent arrays. `coordinate_operators(geometry)` returns one sparse diagonal position operator per spatial coordinate.

## Hamiltonian construction

For each stored oriented edge `(i, j)`, the hopping builder inserts

\[
H_{ij}=t_{ij},\qquad H_{ji}=t_{ij}^{*}.
\]

Therefore a real conventional nearest-neighbour hopping `-t` is specified as `hopping=-t`. Complex edge amplitudes can encode Peierls/link phases, provided the caller supplies amplitudes in the edge ordering returned by `geometry.edges`.

```python
import numpy as np
from qalc_modeling import chain_geometry, graph_hamiltonian

geometry = chain_geometry(12, periodic=True)
phases = np.exp(1j * np.linspace(0.0, 0.4, geometry.n_edges))
model = graph_hamiltonian(geometry, onsite=0.1, hopping=-phases)

validation = model.validate()
if not validation.valid:
    raise RuntimeError(validation.to_dict())

spectrum = model.eigenpairs(k=6)
print(spectrum.eigenvalues)
print(spectrum.residuals)
```

`onsite` can be a scalar or one complex number per site. A physically Hermitian model requires real onsite energies; `Hamiltonian.validate()` checks this after assembly. `hopping` can be a scalar or one complex amplitude per graph edge.

## Validation coverage

The 0.8.1 test suite compares the model builder's open- and periodic-chain spectra with analytical formulas, verifies complex hopping Hermiticity, checks 1D–3D geometry connectivity, and rejects ambiguous or malformed graph inputs.

The builder is intended as a trustworthy small model utility and a starting point for a later basis-aware interface. It is not a replacement for Kwant, PythTB, Wannier90, or first-principles electronic-structure codes.
