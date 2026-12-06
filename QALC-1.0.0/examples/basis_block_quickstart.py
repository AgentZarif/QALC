"""Quickstart for QALC 0.8.2 site/internal basis and block Hamiltonians."""

import numpy as np

from qalc_basis import spinful_basis, spin_operator
from qalc_modeling import block_graph_hamiltonian, chain_geometry

n_sites = 8
geometry = chain_geometry(n_sites, spacing=1.0, periodic=False)
basis = spinful_basis(n_sites)

# A simple local z splitting plus spin-conserving nearest-neighbour hopping.
onsite = np.diag([0.12, -0.12])
hopping = -0.65 * np.eye(basis.n_internal)
model = block_graph_hamiltonian(
    geometry,
    basis,
    onsite_blocks=onsite,
    hopping_blocks=hopping,
    name="8-site spinful chain",
)

validation = model.validate()
if not validation.valid:
    raise RuntimeError(validation.to_dict())

spectrum = model.eigenpairs(k=8)
print("lowest spinful-chain energies:", np.round(spectrum.eigenvalues, 8))
print("maximum relative residual:", float(np.max(spectrum.residuals)))

# Spin operators are observables and are not automatically added to H.
Sx = spin_operator(basis, "x")
Sy = spin_operator(basis, "y")
Sz = spin_operator(basis, "z")
commutator_error = np.linalg.norm((Sx @ Sy - Sy @ Sx - 1j * Sz).toarray())
print("SU(2) commutator residual:", float(commutator_error))
