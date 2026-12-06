"""Quickstart for QALC 0.8.1 graph geometry and model builders."""

import numpy as np

from qalc_modeling import chain_geometry, graph_hamiltonian, rectangular_lattice

# Finite 1D open chain with one orbital per site.
geometry = chain_geometry(12, spacing=1.0, periodic=False)
model = graph_hamiltonian(geometry, onsite=0.0, hopping=-1.0, name="12-site chain")

validation = model.validate()
if not validation.valid:
    raise RuntimeError(validation.to_dict())

spectrum = model.eigenpairs(k=6)
print("1D chain eigenvalues:", np.round(spectrum.eigenvalues, 8))
print("maximum relative residual:", float(np.max(spectrum.residuals)))

# A two-dimensional rectangular finite lattice.
square_geometry = rectangular_lattice((5, 4), spacing=(1.0, 1.0))
square = graph_hamiltonian(square_geometry, onsite=0.15, hopping=-0.8, name="5x4 square")
print("square lattice sites/edges:", square_geometry.n_sites, square_geometry.n_edges)
print("six lowest energies:", np.round(square.eigenpairs(k=6).eigenvalues, 8))
