"""Import a Wannier90 seedname_tb.dat file into a QALC bundle.

Run from the QALC-1.0.0 project directory:
    python examples/wannier90_tb_import_quickstart.py seedname_tb.dat 0 0 0 \
        --output outputs/wannier90-tb-Gamma.qalc
    python examples/wannier90_tb_import_quickstart.py seedname_tb.dat 0.25 0 0 \
        --wsvec seedname_wsvec.dat --output outputs/wannier90-tb-k.qalc

The .tb file carries lattice vectors, H(R), and the three Cartesian position
operators. QALC stores the position arrays as checksummed auxiliary data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from qalc_bundle import save_model_bundle
from qalc_integrations import read_wannier90_tb


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tb_file", type=Path)
    parser.add_argument("k1", type=float)
    parser.add_argument("k2", type=float)
    parser.add_argument("k3", type=float)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--wsvec",
        type=Path,
        help="matching seedname_wsvec.dat for use_ws_distance interpolation",
    )
    parser.add_argument("--max-wsvec-shifts", type=int, default=1_000_000)
    args = parser.parse_args()

    model = read_wannier90_tb(
        args.tb_file,
        wsvec_path=args.wsvec,
        max_total_ws_shifts=args.max_wsvec_shifts,
    )
    k_point = [args.k1, args.k2, args.k3]
    imported = model.to_qalc(k_point)
    saved = save_model_bundle(imported, args.output)
    position_bloch = model.position_operator_bloch(k_point)
    report = {
        "status": "imported",
        "bundle": str(saved),
        "k_point_reduced": k_point,
        "num_wann": model.hamiltonian.num_wann,
        "nrpts": model.hamiltonian.nrpts,
        "lattice_vectors_cartesian_angstrom": model.lattice_vectors_angstrom.tolist(),
        "hamiltonian_eigenvalues_eV": (
            imported.hamiltonian.eigenpairs(
                k=min(6, imported.hamiltonian.dimension)
            ).eigenvalues.tolist()
        ),
        "position_operator_bloch_frobenius_norm_angstrom": [
            float(np.linalg.norm(position_bloch[axis], ord="fro"))
            for axis in range(3)
        ],
        "auxiliary_arrays": {
            name: list(array.shape)
            for name, array in imported.auxiliary_arrays.items()
        },
        "validation": imported.validation.to_dict(),
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
