"""Import a Wannier90 hr.dat file and inspect one Bloch Hamiltonian.

Run:
    python examples/wannier90_import_quickstart.py seedname_hr.dat 0 0 0
    python examples/wannier90_import_quickstart.py lco_hr.dat 0.25 -0.25 0.25 --wsvec lco_wsvec.dat
"""

from __future__ import annotations

import argparse
import json

from qalc_integrations import read_wannier90_hr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hr_file", help="Wannier90 seedname_hr.dat path")
    parser.add_argument("kx", type=float, help="reduced reciprocal coordinate")
    parser.add_argument("ky", type=float, help="reduced reciprocal coordinate")
    parser.add_argument("kz", type=float, help="reduced reciprocal coordinate")
    parser.add_argument("--eigenpairs", type=int, default=6)
    parser.add_argument(
        "--wsvec",
        help="optional matching seedname_wsvec.dat for use_ws_distance interpolation",
    )
    args = parser.parse_args()

    external = read_wannier90_hr(args.hr_file, wsvec_path=args.wsvec)
    imported = external.to_qalc([args.kx, args.ky, args.kz])
    count = min(args.eigenpairs, imported.hamiltonian.dimension)
    spectrum = imported.hamiltonian.eigenpairs(k=count)

    report = {
        "metadata": imported.metadata,
        "validation": imported.validation.to_dict(),
        "eigenvalues_eV": spectrum.eigenvalues.tolist(),
        "eigenpair_method": spectrum.method,
        "max_eigenpair_residual": float(spectrum.residuals.max(initial=0.0)),
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
