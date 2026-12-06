"""Minimal spinful BdG examples: onsite singlet and bond triplet pairing."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from qalc_basis import spinful_basis
from qalc_bdg import (
    bdg_time_reversal_residual,
    bdg_time_reversal_unitary,
    bond_spin_triplet_pairing,
    onsite_spin_singlet_pairing,
    particle_hole_residual,
    site_basis_bdg_hamiltonian,
)


def main() -> None:
    basis = spinful_basis(2)  # site-major: (site 0 up/down, site 1 up/down)
    h_electron = np.kron(np.asarray([[0.0, -1.0], [-1.0, 0.0]]), np.eye(2))

    singlet_delta = onsite_spin_singlet_pairing(basis, [0.25, 0.25])
    singlet_bdg = site_basis_bdg_hamiltonian(basis, h_electron, singlet_delta)

    triplet_delta = bond_spin_triplet_pairing(
        basis, [(0, 1)], amplitudes=0.2, d_vector=(1.0, 0.0, 0.0)
    )
    triplet_bdg = site_basis_bdg_hamiltonian(basis, h_electron, triplet_delta)

    time_reversal = bdg_time_reversal_unitary(basis)
    print("singlet BdG shape:", singlet_bdg.shape)
    print("singlet PHS residual:", particle_hole_residual(singlet_bdg))
    print("singlet TR residual:", bdg_time_reversal_residual(singlet_bdg, time_reversal))
    print("triplet BdG shape:", triplet_bdg.shape)
    print("triplet PHS residual:", particle_hole_residual(triplet_bdg))
    print("real-triplet TR residual:", bdg_time_reversal_residual(triplet_bdg, time_reversal))
    print("singlet eigenvalues:", np.round(np.linalg.eigvalsh(singlet_bdg.toarray()), 8))


if __name__ == "__main__":
    main()
