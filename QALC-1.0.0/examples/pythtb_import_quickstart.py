"""Build a small PythTB model and inspect its QALC import.

Run:
    python examples/pythtb_import_quickstart.py
    python examples/pythtb_import_quickstart.py --finite
    python examples/pythtb_import_quickstart.py --k-point 0.25
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from pythtb import Lattice, TBModel

from qalc_integrations import from_pythtb


def build_model(*, finite: bool) -> TBModel:
    periodic_dirs = [] if finite else [0]
    lattice = Lattice(
        lat_vecs=[[1.0]],
        orb_vecs=[[0.0], [0.5]],
        periodic_dirs=periodic_dirs,
    )
    model = TBModel(lattice=lattice, spinful=False)
    model.set_onsite([0.2, -0.1])
    if finite:
        model.set_hop(-0.7, 0, 1)
    else:
        model.set_hop(-0.7, 0, 1, [0])
        model.set_hop(0.25, 0, 1, [1])
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--finite",
        action="store_true",
        help="build a zero-dimensional finite model instead of a periodic model",
    )
    parser.add_argument(
        "--k-point",
        type=float,
        default=0.25,
        help="reduced reciprocal coordinate for the periodic model",
    )
    args = parser.parse_args()

    model = build_model(finite=args.finite)
    imported = from_pythtb(
        model,
        k_point=None if args.finite else [args.k_point],
    )
    spectrum = imported.hamiltonian.eigenpairs(k=2)
    matrix = imported.hamiltonian.assemble(format="dense")

    report = {
        "metadata": imported.metadata,
        "validation": imported.validation.to_dict(),
        "hamiltonian_real": matrix.real.tolist(),
        "hamiltonian_imag": matrix.imag.tolist(),
        "eigenvalues": spectrum.eigenvalues.tolist(),
        "eigenpair_residuals": spectrum.residuals.tolist(),
        "source_comparison_max_abs": float(
            np.max(
                np.abs(
                    matrix
                    - (
                        model.hamiltonian(flatten_spin_axis=True)
                        if args.finite
                        else model.hamiltonian(
                            k_pts=np.asarray([[args.k_point]], dtype=np.float64),
                            flatten_spin_axis=True,
                        )[0]
                    )
                )
            )
        ),
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
