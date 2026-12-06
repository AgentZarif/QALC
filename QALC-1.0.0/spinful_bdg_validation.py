"""Independent numerical acceptance checks for QALC spinful BdG pairing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from qalc_basis import spinful_basis
from qalc_bdg import (
    bdg_time_reversal_residual,
    bdg_time_reversal_unitary,
    bond_spin_singlet_pairing,
    bond_spin_triplet_pairing,
    onsite_spin_singlet_pairing,
    particle_hole_residual,
    site_basis_bdg_hamiltonian,
)


def relative(a, b) -> float:
    numerator = float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
    denominator = max(float(np.linalg.norm(np.asarray(a))), float(np.linalg.norm(np.asarray(b))), 1.0)
    return numerator / denominator


def main() -> dict:
    basis = spinful_basis(2)
    normal = np.kron(np.asarray([[0.0, -1.0], [-1.0, 0.0]]), np.eye(2))
    tr_u = bdg_time_reversal_unitary(basis)

    onsite = onsite_spin_singlet_pairing(basis, [0.3, 0.3])
    bond_singlet = bond_spin_singlet_pairing(basis, [(0, 1)], 0.2)
    real_triplet = bond_spin_triplet_pairing(basis, [(0, 1)], 0.2, d_vector=(1, 0, 0))
    imaginary_triplet = bond_spin_triplet_pairing(basis, [(0, 1)], 0.2, d_vector=(1j, 0, 0))

    singlet_bdg = site_basis_bdg_hamiltonian(basis, normal, onsite)
    bond_singlet_bdg = site_basis_bdg_hamiltonian(basis, normal, bond_singlet)
    real_triplet_bdg = site_basis_bdg_hamiltonian(basis, normal, real_triplet)
    imaginary_triplet_bdg = site_basis_bdg_hamiltonian(basis, normal, imaginary_triplet)

    one_site_basis = spinful_basis(1)
    xi, pair_amplitude = -0.6, 0.8
    one_site_h = xi * sparse.identity(2, format="csr", dtype=np.complex128)
    one_site_delta = onsite_spin_singlet_pairing(one_site_basis, pair_amplitude)
    one_site_bdg = site_basis_bdg_hamiltonian(one_site_basis, one_site_h, one_site_delta)
    measured = np.linalg.eigvalsh(one_site_bdg.toarray())
    expected = np.asarray([-1.0, -1.0, 1.0, 1.0])

    checks = {
        "onsite_singlet_antisymmetry_residual": relative(onsite.toarray(), -onsite.toarray().T),
        "bond_singlet_antisymmetry_residual": relative(bond_singlet.toarray(), -bond_singlet.toarray().T),
        "real_triplet_antisymmetry_residual": relative(real_triplet.toarray(), -real_triplet.toarray().T),
        "singlet_bdg_hermiticity_residual": relative(singlet_bdg.toarray(), singlet_bdg.toarray().conj().T),
        "singlet_particle_hole_residual": particle_hole_residual(singlet_bdg),
        "bond_singlet_particle_hole_residual": particle_hole_residual(bond_singlet_bdg),
        "real_triplet_particle_hole_residual": particle_hole_residual(real_triplet_bdg),
        "singlet_time_reversal_residual": bdg_time_reversal_residual(singlet_bdg, tr_u),
        "bond_singlet_time_reversal_residual": bdg_time_reversal_residual(bond_singlet_bdg, tr_u),
        "real_triplet_time_reversal_residual": bdg_time_reversal_residual(real_triplet_bdg, tr_u),
        "imaginary_triplet_time_reversal_residual": bdg_time_reversal_residual(imaginary_triplet_bdg, tr_u),
        "isolated_site_spectrum_max_abs_error": float(np.max(np.abs(measured - expected))),
    }
    # All identity residuals must be at floating-point noise. The real triplet
    # is intentionally expected to break T in this convention/model.
    for key, value in checks.items():
        if key == "real_triplet_time_reversal_residual":
            if value <= 1e-3:
                raise AssertionError(f"expected real triplet to break time reversal, got {value}")
        elif value >= 1e-11:
            raise AssertionError(f"{key} failed: {value}")

    report = {
        "release": "0.8.6",
        "scope": "static spinful BdG matrix validation; not a self-consistent or interacting solver",
        "basis": {"n_sites": basis.n_sites, "n_internal": basis.n_internal, "electron_dimension": basis.dimension},
        "bdg_dimension": int(singlet_bdg.shape[0]),
        "checks": checks,
        "expectations": {
            "singlet_preserves_time_reversal": True,
            "real_triplet_breaks_time_reversal_in_test_model": True,
            "imaginary_triplet_preserves_time_reversal_in_test_model": True,
            "isolated_singlet_site_spectrum": expected.tolist(),
        },
    }
    output = Path(__file__).resolve().parent / "data" / "qalc_0.8.6_spinful_bdg_validation.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Saved: {output.relative_to(Path(__file__).resolve().parent)}")
    return report


if __name__ == "__main__":
    main()
