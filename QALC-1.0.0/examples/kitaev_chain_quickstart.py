"""Small runnable example of QALC's spinless BdG/Kitaev-chain layer."""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Permit execution directly from a clean source-tree checkout as well as
# from an installed QALC environment.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if (PROJECT_ROOT / "qalc_bdg.py").is_file() and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qalc_bdg import (
    kitaev_chain_bdg,
    kitaev_is_topological,
    majorana_edge_diagnostics,
    particle_hole_residual,
)


def main() -> None:
    parameters = {"hopping": 1.0, "chemical_potential": 0.3, "pairing": 0.6}
    matrix = kitaev_chain_bdg(40, **parameters, boundary="open")
    report = {
        "parameters": parameters,
        "bulk_parameter_criterion": kitaev_is_topological(**parameters),
        "particle_hole_relative_residual": particle_hole_residual(matrix),
        "finite_chain_diagnostic": majorana_edge_diagnostics(
            matrix, edge_sites=3, zero_tolerance=1.0e-7, n_modes=4
        ),
        "scope_warning": (
            "Near-zero energy and end probability are numerical diagnostics; "
            "they do not by themselves prove protected Majorana physics."
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
