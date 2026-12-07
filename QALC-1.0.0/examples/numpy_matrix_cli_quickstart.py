"""Create a small dense H/S NPZ file for the QALC matrix importer.

Run from the QALC-1.0.0 project directory:
    python examples/numpy_matrix_cli_quickstart.py
    qalc import --provider matrix --input external-model.npz \
        --output outputs/external-model.qalc
    qalc inspect outputs/external-model.qalc
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main() -> Path:
    """Write a deterministic two-orbital generalized eigenproblem."""
    hamiltonian = np.asarray(
        [[-0.4, -0.15], [-0.15, 0.6]],
        dtype=np.float64,
    )
    overlap = np.asarray(
        [[1.0, 0.04], [0.04, 1.0]],
        dtype=np.float64,
    )
    destination = Path("external-model.npz")
    metadata_path = Path("model-metadata.json")
    np.savez(destination, H=hamiltonian, S=overlap)
    metadata_path.write_text(
        json.dumps({
            "energy_unit": "eV",
            "basis_order": ["orbital-0", "orbital-1"],
            "parameters": {"coupling": 0.15},
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {destination.resolve()}")
    print(f"Wrote {metadata_path.resolve()}")
    return destination


if __name__ == "__main__":
    main()
