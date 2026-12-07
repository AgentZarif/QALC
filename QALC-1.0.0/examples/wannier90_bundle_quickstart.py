"""Save and reopen an imported Wannier90 Bloch Hamiltonian as a .qalc bundle."""

from __future__ import annotations

import argparse

from qalc_bundle import load_model_bundle, save_model_bundle
from qalc_integrations import read_wannier90_hr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hr_file")
    parser.add_argument("bundle_file")
    parser.add_argument("kx", type=float)
    parser.add_argument("ky", type=float)
    parser.add_argument("kz", type=float)
    args = parser.parse_args()

    hr = read_wannier90_hr(args.hr_file)
    imported = hr.to_qalc([args.kx, args.ky, args.kz])
    save_model_bundle(imported, args.bundle_file)
    reopened = load_model_bundle(args.bundle_file)
    print(f"Saved and revalidated {reopened.hamiltonian.name}")
    print(f"Dimension: {reopened.hamiltonian.dimension}")
    print(f"Provider: {reopened.metadata.get('provider', 'unknown')}")
    print(f"Validation: {reopened.validation.status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
