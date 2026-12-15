"""Reproducible resource benchmark for a fixed-Sz Heisenberg chain.

Run from QALC-1.0.0:
    python -m examples.heisenberg_ed_benchmark --sites 18 --n-up 9
"""

from __future__ import annotations

import argparse
import json
from time import perf_counter

from qalc_manybody import HeisenbergChainED


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=16)
    parser.add_argument("--n-up", type=int, default=None)
    parser.add_argument("--jxy", type=float, default=1.0)
    parser.add_argument("--jz", type=float, default=1.0)
    parser.add_argument("--field-z", type=float, default=0.0)
    parser.add_argument("--periodic", action="store_true")
    parser.add_argument("--max-basis-states", type=int, default=250_000)
    parser.add_argument("--tolerance", type=float, default=1.0e-10)
    args = parser.parse_args()

    model = HeisenbergChainED(
        args.sites,
        n_up=args.n_up,
        exchange_xy=args.jxy,
        exchange_z=args.jz,
        field_z=args.field_z,
        periodic=args.periodic,
        max_basis_states=args.max_basis_states,
    )
    started = perf_counter()
    ground = model.lowest_eigenpairs(tolerance=args.tolerance)
    solve_seconds = perf_counter() - started
    ground_state = ground.eigenvectors[:, 0]
    half_chain = tuple(range(args.sites // 2))
    half_chain_entropy_bits = model.entanglement_entropy(
        ground_state,
        half_chain,
    )
    nearest_neighbour_correlations = [
        model.spin_dot_correlation(ground_state, i, i + 1)
        for i in range(args.sites - 1)
    ]
    entanglement_profile = model.entanglement_profile(ground_state)
    energy_variance = model.energy_variance(ground_state)

    print(
        json.dumps(
            {
                "model": "spin-1/2 XXZ chain",
                "n_sites": model.n_sites,
                "n_up": model.n_up,
                "total_Sz": model.basis.magnetization,
                "boundary": "periodic" if model.periodic else "open",
                "Jxy": model.exchange_xy,
                "Jz": model.exchange_z,
                "hz": model.field_z,
                "sector_dimension": model.dimension,
                "nnz": model.nonzero_count,
                "csr_storage_bytes": model.csr_storage_bytes,
                "dense_complex128_bytes": model.dense_matrix_bytes,
                "build_seconds": model.build_time_seconds,
                "ground_state_solve_seconds": solve_seconds,
                "ground_state_energy": float(ground.eigenvalues[0]),
                "relative_eigenpair_residual": float(ground.residuals[0]),
                "energy_variance": energy_variance,
                "half_chain_sites": list(half_chain),
                "half_chain_von_neumann_entropy_bits": half_chain_entropy_bits,
                "contiguous_bipartition_entanglement_profile_bits": entanglement_profile.tolist(),
                "nearest_neighbour_spin_dot_correlations": nearest_neighbour_correlations,
                "eigensolver": ground.method,
                "interpretation": (
                    "Exact diagonalization in the selected fixed-Sz sector; "
                    "memory is CSR array storage, not total process peak RSS."
                ),
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
