"""QALC 0.8.3 quickstart for spinful physical operator terms.

Uses a dimensionless pedagogical geometry and rescaled Peierls constants. For
SI calculations, see docs/PHYSICAL_OPERATORS.md and use metre coordinates,
A in T*m, charge in C, and hbar in J*s.
"""

from __future__ import annotations

import numpy as np

from qalc_basis import spinful_basis
from qalc_hamiltonian import Hamiltonian
from qalc_modeling import rectangular_lattice
from qalc_physics import (
    peierls_hopping_term,
    rashba_hopping_term,
    symmetric_gauge_vector_potential,
    zeeman_term,
)


def main() -> None:
    geometry = rectangular_lattice((4, 3), spacing=1.0)
    basis = spinful_basis(geometry.n_sites)
    hopping = -1.0 * np.eye(2, dtype=complex)

    # Example field is defined in dimensionless rescaled units for this demo.
    vector_potential = symmetric_gauge_vector_potential((0.0, 0.0, 0.025))
    model = Hamiltonian(basis.dimension, name="spinful square lattice toy model")
    model.add_term(
        peierls_hopping_term(
            geometry, basis, hopping, vector_potential, charge=1.0, hbar=1.0,
        )
    )
    model.add_term(rashba_hopping_term(geometry, basis, 0.12))
    model.add_term(zeeman_term(basis, (0.0, 0.0, 0.08), bohr_magneton=1.0))

    validation = model.validate(require_hermitian=True)
    result = model.eigenpairs(k=4, which="SA")
    print(f"dimension: {basis.dimension}")
    print(f"Hermitian: {validation.valid}")
    print(f"lowest four eigenvalues: {np.array2string(result.eigenvalues, precision=8)}")
    print(f"maximum eigenpair residual: {np.max(result.residuals):.3e}")


if __name__ == "__main__":
    main()
