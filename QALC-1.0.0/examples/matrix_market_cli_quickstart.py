"""Create Matrix Market sparse H/S files for the QALC matrix CLI.

Run from the QALC-1.0.0 project directory:

    python examples/matrix_market_cli_quickstart.py
    qalc import --provider matrix --matrix-format matrix_market \
        --input matrix-market-hamiltonian.mtx \
        --overlap-input matrix-market-overlap.mtx \
        --metadata matrix-market-metadata.json \
        --output matrix-market-model.qalc
    qalc evaluate matrix-market-model.qalc --eigenpairs 2
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import io as scipy_io
from scipy import sparse


def main(output_dir: Path = Path(".")) -> tuple[Path, Path, Path]:
    """Write a deterministic two-orbital generalized Matrix Market model."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hamiltonian = sparse.coo_matrix(
        np.asarray([[-0.4, -0.15], [-0.15, 0.6]], dtype=np.float64)
    )
    overlap = sparse.coo_matrix(
        np.asarray([[1.0, 0.04], [0.04, 1.0]], dtype=np.float64)
    )
    h_path = output_dir / "matrix-market-hamiltonian.mtx"
    s_path = output_dir / "matrix-market-overlap.mtx"
    metadata_path = output_dir / "matrix-market-metadata.json"

    scipy_io.mmwrite(h_path, hamiltonian)
    scipy_io.mmwrite(s_path, overlap)
    metadata_path.write_text(
        json.dumps(
            {
                "energy_unit": "eV",
                "basis_order": ["orbital-0", "orbital-1"],
                "source_format": "Matrix Market coordinate H/S",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Wrote {h_path.resolve()}")
    print(f"Wrote {s_path.resolve()}")
    print(f"Wrote {metadata_path.resolve()}")
    return h_path, s_path, metadata_path


if __name__ == "__main__":
    main()
