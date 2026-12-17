"""Compare QALC fixed-sector ED with the optional Quimb two-site DMRG bridge."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

from qalc_manybody import HeisenbergChainED
from qalc_tensornetwork import run_quimb_dmrg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=10)
    parser.add_argument(
        "--bond-dimensions", type=int, nargs="+", default=[4, 8, 16, 32]
    )
    parser.add_argument("--cutoff", type=float, default=1.0e-10)
    parser.add_argument("--tolerance", type=float, default=1.0e-10)
    parser.add_argument("--max-sweeps", type=int, default=8)
    args = parser.parse_args()

    model = HeisenbergChainED(args.sites, args.sites // 2)
    exact_started = perf_counter()
    exact = model.lowest_eigenpairs(k=1)
    exact_solve_seconds = perf_counter() - exact_started
    exact_state = exact.eigenvectors[:, 0]
    exact_correlations = [
        model.spin_dot_correlation(exact_state, site, site + 1)
        for site in range(model.n_sites - 1)
    ]
    exact_entropy_profile = model.entanglement_profile(exact_state)
    dmrg_started = perf_counter()
    dmrg = run_quimb_dmrg(
        model,
        bond_dimensions=tuple(args.bond_dimensions),
        cutoff=args.cutoff,
        tolerance=args.tolerance,
        max_sweeps=args.max_sweeps,
    )
    dmrg_adapter_seconds = perf_counter() - dmrg_started
    exact_energy = float(exact.eigenvalues[0])
    output = {
        "model": "spin-1/2 isotropic antiferromagnetic Heisenberg chain",
        "sites": model.n_sites,
        "n_up": model.n_up,
        "boundary_conditions": "open",
        "exchange_xy": model.exchange_xy,
        "exchange_z": model.exchange_z,
        "exact_diagonalization": {
            "sector_dimension": model.dimension,
            "ground_energy": exact_energy,
            "eigensolver_seconds": exact_solve_seconds,
            "nearest_neighbour_spin_dot_correlations": exact_correlations,
            "contiguous_cut_entanglement_profile_bits": exact_entropy_profile.tolist(),
        },
        "quimb_dmrg": {
            "backend": "DMRG2",
            "version": dmrg.quimb_version,
            "ground_energy": dmrg.energy,
            "state_energy_expectation": dmrg.state_energy_expectation,
            "energy_variance": dmrg.energy_variance,
            "converged": dmrg.converged,
            "energy_history": list(dmrg.energy_history),
            "sweep_count": dmrg.sweep_count,
            "requested_bond_dimension_schedule": list(dmrg.bond_dimensions),
            "observed_bond_dimensions": list(dmrg.observed_bond_dimensions),
            "max_observed_bond_dimension": dmrg.max_observed_bond_dimension,
            "dmrg_solve_seconds": dmrg.dmrg_solve_seconds,
            "adapter_total_seconds": dmrg_adapter_seconds,
            "cutoff": dmrg.cutoff,
            "tolerance": dmrg.tolerance,
            "max_sweeps": dmrg.max_sweeps,
            "total_sz_expectation": dmrg.total_sz_expectation,
            "nearest_neighbour_spin_dot_correlations": list(dmrg.spin_dot_correlations),
            "contiguous_cut_entanglement_profile_bits": list(dmrg.entanglement_profile_bits),
        },
        "absolute_energy_difference": abs(dmrg.energy - exact_energy),
        "maximum_absolute_spin_correlation_difference": max(
            abs(a - b)
            for a, b in zip(dmrg.spin_dot_correlations, exact_correlations)
        ),
        "maximum_absolute_entanglement_entropy_difference_bits": max(
            abs(a - float(b))
            for a, b in zip(
                dmrg.entanglement_profile_bits, exact_entropy_profile
            )
        ),
        "energy_difference_per_site": (dmrg.energy - exact_energy) / model.n_sites,
        "interpretation": (
            "A small-system agreement check only; timings are machine-dependent and do not establish a "
            "hardware-independent performance advantage or a general DMRG capability."
        ),
    }
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
