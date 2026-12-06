"""Reproduce the numerical checks recorded for QALC 0.8.5 BdG support."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from qalc_bdg import (
    kitaev_bloch_hamiltonian,
    kitaev_chain_bdg,
    kitaev_is_topological,
    kitaev_positive_energy,
    majorana_edge_diagnostics,
    particle_hole_residual,
)


def main() -> dict:
    hopping, mu, pairing, n_periodic = 1.0, 0.43, 0.72, 18
    ring = kitaev_chain_bdg(
        n_periodic,
        hopping=hopping,
        chemical_potential=mu,
        pairing=pairing,
        boundary="periodic",
    )
    ring_dense = ring.toarray()
    hermitian_residual = float(np.linalg.norm(ring_dense - ring_dense.conj().T) / max(np.linalg.norm(ring_dense), 1.0))
    ph_residual = particle_hole_residual(ring)
    finite_eigenvalues = np.linalg.eigvalsh(ring_dense)
    momenta = 2.0 * np.pi * np.arange(n_periodic) / n_periodic
    bloch_eigenvalues = np.sort(
        np.concatenate(
            [
                np.linalg.eigvalsh(
                    kitaev_bloch_hamiltonian(
                        float(k), hopping=hopping, chemical_potential=mu, pairing=pairing
                    )
                )
                for k in momenta
            ]
        )
    )
    periodic_spectrum_error = float(np.max(np.abs(finite_eigenvalues - bloch_eigenvalues)))

    momenta_dense = np.linspace(-np.pi, np.pi, 101)
    dispersion_error = 0.0
    for k in momenta_dense:
        numeric = np.linalg.eigvalsh(
            kitaev_bloch_hamiltonian(float(k), hopping=1.1, chemical_potential=-0.37, pairing=0.63 + 0.2j)
        )
        analytic = kitaev_positive_energy(
            float(k), hopping=1.1, chemical_potential=-0.37, pairing=0.63 + 0.2j
        )
        dispersion_error = max(dispersion_error, float(np.max(np.abs(numeric - np.array([-analytic, analytic])))))

    topological = kitaev_chain_bdg(40, hopping=1.0, chemical_potential=0.3, pairing=0.6)
    topological_diag = majorana_edge_diagnostics(
        topological, edge_sites=3, zero_tolerance=1.0e-7, n_modes=4
    )
    trivial = kitaev_chain_bdg(24, hopping=1.0, chemical_potential=3.0, pairing=0.5)
    trivial_diag = majorana_edge_diagnostics(
        trivial, edge_sites=2, zero_tolerance=1.0e-8, n_modes=4
    )

    report = {
        "release": "0.8.5",
        "scope": "spinless Kitaev-chain and finite-matrix BdG software validation; not a new physical discovery",
        "convention": "particle-first Nambu basis; H_BdG=[[h,Delta],[-Delta.conj(),-h.conj()]]; Delta.T=-Delta; C=tau_x K",
        "periodic_ring": {
            "n_sites": n_periodic,
            "hermiticity_relative_frobenius_residual": hermitian_residual,
            "particle_hole_relative_frobenius_residual": ph_residual,
            "max_abs_finite_vs_discrete_bloch_eigenvalue_error": periodic_spectrum_error,
        },
        "bloch_dispersion": {
            "sample_count": len(momenta_dense),
            "max_abs_eigenvalue_vs_analytic_formula_error": dispersion_error,
        },
        "topological_open_chain_control": {
            "n_sites": 40,
            "parameters": {"hopping": 1.0, "chemical_potential": 0.3, "pairing": 0.6},
            "bulk_parameter_criterion": kitaev_is_topological(hopping=1.0, chemical_potential=0.3, pairing=0.6),
            "near_zero_diagnostic": topological_diag,
        },
        "trivial_open_chain_control": {
            "n_sites": 24,
            "parameters": {"hopping": 1.0, "chemical_potential": 3.0, "pairing": 0.5},
            "bulk_parameter_criterion": kitaev_is_topological(hopping=1.0, chemical_potential=3.0, pairing=0.5),
            "near_zero_diagnostic": trivial_diag,
        },
        "acceptance": {
            "hermiticity_below_1e-12": hermitian_residual < 1.0e-12,
            "particle_hole_below_1e-12": ph_residual < 1.0e-12,
            "periodic_spectrum_error_below_1e-10": periodic_spectrum_error < 1.0e-10,
            "analytic_dispersion_error_below_1e-10": dispersion_error < 1.0e-10,
            "topological_control_two_near_zero_modes": topological_diag["near_zero_mode_count"] == 2,
            "trivial_control_no_near_zero_modes": trivial_diag["near_zero_mode_count"] == 0,
        },
    }
    report["all_acceptance_checks_passed"] = all(report["acceptance"].values())
    out = Path(__file__).resolve().parent / "data" / "qalc_0.8.5_bdg_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["all_acceptance_checks_passed"]:
        raise SystemExit("BdG validation failed")
    return report


if __name__ == "__main__":
    main()
