"""Create sparse SciPy CSR/CSC H/S files for QALC's matrix CLI.

Run from the QALC-1.0.0 project directory:

    python examples/scipy_sparse_matrix_cli_quickstart.py
    qalc import --provider matrix --matrix-format scipy_sparse_npz \
        --input sparse-hamiltonian.npz --overlap-input sparse-overlap.npz \
        --metadata sparse-metadata.json --output sparse-model.qalc
    qalc inspect sparse-model.qalc
    qalc evaluate sparse-model.qalc --eigenpairs 2
"""

from __future__ import annotations

import json
from pathlib import Path

from scipy import sparse


def main(output_dir: Path = Path(".")) -> tuple[Path, Path, Path]:
    """Write a deterministic two-orbital generalized sparse eigenproblem."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hamiltonian = sparse.csr_matrix(
        [[-0.4, -0.15], [-0.15, 0.6]],
        dtype="float64",
    )
    overlap = sparse.csc_matrix(
        [[1.0, 0.04], [0.04, 1.0]],
        dtype="float64",
    )
    h_path = output_dir / "sparse-hamiltonian.npz"
    s_path = output_dir / "sparse-overlap.npz"
    metadata_path = output_dir / "sparse-metadata.json"

    sparse.save_npz(h_path, hamiltonian)
    sparse.save_npz(s_path, overlap)
    metadata_path.write_text(
        json.dumps(
            {
                "energy_unit": "eV",
                "basis_order": ["orbital-0", "orbital-1"],
                "source_format": "SciPy CSR Hamiltonian + CSC overlap",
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
