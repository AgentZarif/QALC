"""Reproducible phase and disorder sweeps for QALC's 2D chiral p-wave model.

Run from the project directory:
    python stage9_superconducting_topology.py --output-dir outputs/stage9

The sweep compares the clean Bloch FHS Chern number with the finite-torus BdG
Bott index, then measures Bott-index stability over seeded scalar-disorder
realizations.  The output is a numerical benchmark of this model, not a claim
about a material or a universal disorder threshold.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

from qalc_superconducting_topology import (
    SuperconductingTopologyError,
    bdg_bott_index,
    chiral_pwave_bulk_topology,
    chiral_pwave_square_lattice,
)


def run_phase_sweep(
    chemical_potentials: Iterable[float] = (-5.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 5.0),
    *, nx: int = 8, ny: int = 8, hopping: float = 1.0,
    pairing: complex = 0.5, mesh_size: int = 31,
) -> list[dict]:
    """Compare clean Bloch FHS and finite-periodic real-space Bott indices."""
    rows = []
    for mu in chemical_potentials:
        bulk = chiral_pwave_bulk_topology(
            hopping=hopping, chemical_potential=float(mu), pairing=pairing, mesh_size=mesh_size
        )
        torus = chiral_pwave_square_lattice(
            nx, ny, hopping=hopping, chemical_potential=float(mu),
            pairing=pairing, boundary="periodic",
        )
        bott = bdg_bott_index(torus.hamiltonian, torus.coordinates, nx, ny)
        rows.append({
            "chemical_potential": float(mu),
            "bloch_chern": int(bulk["chern_number"]),
            "bloch_minimum_direct_gap": float(bulk["minimum_direct_band_gap"]),
            "bott_index": bott.index,
            "bott_defined": bool(bott.defined),
            "bott_reason": bott.reason,
            "bott_occupied_gap": float(bott.occupied_gap),
            "agreement": bool(bott.defined and bott.index == bulk["chern_number"]),
        })
    return rows


def run_disorder_sweep(
    disorder_amplitudes: Iterable[float] = (0.0, 0.1, 0.2, 0.4, 0.6),
    seeds: Iterable[int] = (11, 29, 47),
    *, nx: int = 8, ny: int = 8, hopping: float = 1.0,
    chemical_potential: float = -2.0, pairing: complex = 0.5,
) -> list[dict]:
    """Evaluate Bott-index stability for each scalar-disorder realization."""
    rows = []
    for amplitude in disorder_amplitudes:
        for seed in seeds:
            model = chiral_pwave_square_lattice(
                nx, ny, hopping=hopping, chemical_potential=chemical_potential,
                pairing=pairing, boundary="periodic",
                disorder_amplitude=float(amplitude), disorder_seed=int(seed),
            )
            result = bdg_bott_index(model.hamiltonian, model.coordinates, nx, ny)
            rows.append({
                "disorder_amplitude_half_width": float(amplitude),
                "seed": int(seed),
                "bott_index": result.index,
                "defined": bool(result.defined),
                "reason": result.reason,
                "occupied_gap": float(result.occupied_gap),
                "min_projected_singular_value_x": result.min_projected_singular_value_x,
                "min_projected_singular_value_y": result.min_projected_singular_value_y,
            })
    return rows


def write_outputs(output_dir: Path, phase_rows: list[dict], disorder_rows: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("phase_sweep.csv", phase_rows), ("disorder_sweep.csv", disorder_rows)):
        if rows:
            with (output_dir / filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    summary = {
        "model": "spinless square-lattice chiral p-wave BdG",
        "normal_state": "xi(k)=-2t(cos(kx)+cos(ky))-mu",
        "pairing": "Delta(k)=2i*Delta*sin(kx)-2*Delta*sin(ky)",
        "phase_sweep": phase_rows,
        "disorder_sweep": disorder_rows,
        "interpretation": (
            "Clean FHS and finite-torus Bott comparisons, plus seeded scalar-disorder tests. "
            "Finite-size model diagnostics only; not material predictions or a universal disorder threshold."
        ),
    }
    (output_dir / "stage9_validation.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - optional report visualization
        return
    if phase_rows:
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        ax.step(
            [row["chemical_potential"] for row in phase_rows],
            [row["bloch_chern"] for row in phase_rows],
            where="mid", label="Bloch FHS Chern", linewidth=2.0,
        )
        ax.scatter(
            [row["chemical_potential"] for row in phase_rows],
            [row["bott_index"] if row["bott_defined"] else float("nan") for row in phase_rows],
            marker="o", label="Finite-torus Bott",
        )
        ax.set(xlabel="Chemical potential mu [hopping units]", ylabel="Occupied BdG Chern index",
               title="Clean chiral p-wave phase sweep")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "clean_phase_sweep.png", dpi=180)
        plt.close(fig)
    if disorder_rows:
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        amplitudes = sorted({row["disorder_amplitude_half_width"] for row in disorder_rows})
        for amplitude in amplitudes:
            group = [row for row in disorder_rows if row["disorder_amplitude_half_width"] == amplitude]
            defined_values = [row["bott_index"] for row in group if row["defined"]]
            if defined_values:
                ax.scatter([amplitude] * len(defined_values), defined_values, alpha=0.8)
        ax.set(xlabel="Scalar disorder half-width W", ylabel="Finite-torus Bott index",
               title="Disorder realizations in the clean C=+1 phase")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "disorder_bott_sweep.png", dpi=180)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage9"))
    parser.add_argument("--nx", type=int, default=8)
    parser.add_argument("--ny", type=int, default=8)
    args = parser.parse_args()
    phase = run_phase_sweep(nx=args.nx, ny=args.ny)
    disorder = run_disorder_sweep(nx=args.nx, ny=args.ny)
    write_outputs(args.output_dir, phase, disorder)
    agreement = sum(row["agreement"] for row in phase)
    defined = sum(row["defined"] for row in disorder)
    print(f"phase rows: {len(phase)}; FHS/Bott agreements: {agreement}/{len(phase)}")
    print(f"disorder realizations: {len(disorder)}; defined Bott results: {defined}/{len(disorder)}")
    print(f"wrote {args.output_dir / 'stage9_validation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
