"""Reproducible Stage 10 class-D scaling, Pfaffian, twist, and disorder study.

Run:
    python stage10_class_d_research.py --output-dir outputs/stage10

This script is an auditable finite-size experiment suite for QALC's clean and
random-potential square-lattice chiral p-wave BdG benchmark. It does not claim
thermodynamic scaling, a mobility gap, or a materials prediction.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from qalc_class_d import (
    boundary_twist_spectral_flow,
    class_d_pfaffian_parity,
    disorder_class_d_sweep,
    finite_size_bott_scaling,
)
from qalc_superconducting_topology import chiral_pwave_bulk_topology
from qalc_statistics import analyze_class_d_ensembles


def run_pfaffian_parity_sweep(
    chemical_potentials: Iterable[float] = (-5, -3, -2, -1, 1, 2, 3, 5),
    *, hopping: float = 1.0, pairing: complex = 0.5, mesh_size: int = 31,
) -> list[dict]:
    rows = []
    for mu in chemical_potentials:
        fhs = chiral_pwave_bulk_topology(
            hopping=hopping, chemical_potential=float(mu), pairing=pairing,
            mesh_size=mesh_size,
        )
        pf = class_d_pfaffian_parity(
            hopping=hopping, chemical_potential=float(mu), pairing=pairing,
        )
        rows.append({
            "chemical_potential": float(mu),
            "fhs_chern": int(fhs["chern_number"]),
            "fhs_chern_parity": abs(int(fhs["chern_number"])) % 2,
            "pfaffian_parity_sign": int(pf["class_d_pfaffian_parity"]),
            "pfaffian_chern_parity": int(pf["chern_parity"]),
            "parity_agreement": int(pf["chern_parity"]) == abs(int(fhs["chern_number"])) % 2,
            "minimum_direct_band_gap": float(fhs["minimum_direct_band_gap"]),
            "pfaffian_trim_values": [item["pfaffian_real"] for item in pf["trim_records"]],
        })
    return rows


def run_critical_window_finite_size_scan(
    sizes: Iterable[int] = (6, 8, 10, 12),
    disorder_amplitudes: Iterable[float] = (3.5, 4.0, 4.5),
    seeds: Iterable[int] = (11, 29, 47, 71, 101, 131, 151, 181, 211, 251),
    *, hopping: float = 1.0, chemical_potential: float = -2.0, pairing: complex = 0.5,
) -> dict:
    """Resolve the finite-size disorder crossover with matched seed sets."""
    from qalc_superconducting_topology import chiral_pwave_square_lattice, bdg_bott_index
    rows = []
    summaries = []
    seed_values = list(seeds)
    for size in sizes:
        for amplitude in disorder_amplitudes:
            sample_rows = []
            for seed in seed_values:
                model = chiral_pwave_square_lattice(
                    int(size), int(size), hopping=hopping,
                    chemical_potential=chemical_potential, pairing=pairing,
                    boundary="periodic", disorder_amplitude=float(amplitude),
                    disorder_seed=int(seed),
                )
                result = bdg_bott_index(model.hamiltonian, model.coordinates, int(size), int(size))
                row = {
                    "linear_size": int(size), "n_sites": int(size) ** 2,
                    "disorder_amplitude": float(amplitude), "seed": int(seed),
                    "bott_index": result.index, "bott_defined": bool(result.defined),
                    "occupied_unoccupied_gap": float(result.occupied_gap),
                    "minimum_positive_energy": float(result.occupied_gap / 2.0),
                    "reason": result.reason,
                }
                rows.append(row)
                sample_rows.append(row)
            defined = [r for r in sample_rows if r["bott_defined"]]
            indices = [r["bott_index"] for r in defined]
            gaps = [r["minimum_positive_energy"] for r in sample_rows]
            summaries.append({
                "linear_size": int(size), "disorder_amplitude": float(amplitude),
                "sample_count": len(sample_rows), "defined_fraction": len(defined) / len(sample_rows),
                "topological_index_fraction": sum(v == 1 for v in indices) / len(sample_rows),
                "trivial_index_fraction": sum(v == 0 for v in indices) / len(sample_rows),
                "undefined_fraction": 1.0 - len(defined) / len(sample_rows),
                "bott_indices": indices,
                "median_minimum_positive_energy": float(np.median(gaps)),
                "minimum_positive_energy": float(min(gaps)),
            })
    return {
        "records": rows, "summaries": summaries,
        "interpretation": "finite-size disorder crossover resolved over matched seeds; no universal critical W is inferred",
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    # JSON-encode list-valued fields to retain a rectangular CSV.
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def create_figures(output_dir: Path, payload: dict) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return []
    names: list[str] = []

    parity = payload["pfaffian_parity_sweep"]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    x = [r["chemical_potential"] for r in parity]
    ax.step(x, [r["fhs_chern"] for r in parity], where="mid", linewidth=2, label="FHS Chern")
    ax.scatter(x, [r["pfaffian_parity_sign"] for r in parity], marker="s", label="Pfaffian parity sign")
    ax.set(xlabel="Chemical potential μ [t]", ylabel="Integer / parity sign",
           title="Independent clean class-D cross-check")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "FIG7_class_d_pfaffian_crosscheck.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    names.append(path.name)

    clean = payload["finite_size_clean"]["size_summaries"]
    disordered = payload["finite_size_disordered"]["size_summaries"]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.plot([r["linear_size"] for r in clean], [r["minimum_positive_energy_median"] for r in clean],
            marker="o", label="Clean")
    ax.plot([r["linear_size"] for r in disordered], [r["minimum_positive_energy_median"] for r in disordered],
            marker="s", label="Disorder W=0.5; median over seeds")
    ax.set(xlabel="Linear lattice size L", ylabel="Minimum positive BdG energy [t]",
           title="Finite-size spectral-gap trend (not extrapolated)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "FIG8_class_d_finite_size_scaling.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    names.append(path.name)

    disorder = payload["disorder_sweep"]["disorder_summaries"]
    fig, ax1 = plt.subplots(figsize=(7.2, 4.3))
    w = [r["disorder_amplitude"] for r in disorder]
    ax1.plot(w, [r["minimum_positive_energy_median"] for r in disorder], marker="o", label="Median minimum positive energy")
    ax1.set(xlabel="Uniform onsite disorder half-width W [t]", ylabel="Median minimum positive energy [t]",
            title="Disorder scan: topology, gap, and localization proxies")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(w, [r["topological_index_fraction"] for r in disorder], marker="s", label="Bott=+1 fraction")
    ax2.set_ylabel("Fraction of samples with Bott index +1")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], loc="best")
    fig.tight_layout()
    path = output_dir / "FIG9_class_d_disorder_transition_scan.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    names.append(path.name)

    critical = payload["critical_window_finite_size_scan"]["summaries"]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    sizes = sorted({r["linear_size"] for r in critical})
    for size in sizes:
        group = sorted((r for r in critical if r["linear_size"] == size), key=lambda r: r["disorder_amplitude"])
        ax.plot([r["disorder_amplitude"] for r in group],
                [r["topological_index_fraction"] for r in group], marker="o", label=f"L={size}")
    ax.set(xlabel="Uniform onsite disorder half-width W [t]", ylabel="Fraction with Bott index +1",
           ylim=(-0.05, 1.05), title="Finite-size disorder crossover (10 seeds per point)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "FIG11_class_d_critical_window_scaling.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    names.append(path.name)

    twist = payload["boundary_twist_spectral_flow"]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    angles = [r["twist_angle"] for r in twist["records"]]
    gaps = [r["minimum_positive_energy"] for r in twist["records"]]
    ax.plot(np.asarray(angles) / (2*np.pi), gaps, marker="o")
    ax.set(xlabel="Boundary twist θ / 2π", ylabel="Minimum positive BdG energy [t]",
           title="Boundary-twist spectral sensitivity")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = output_dir / "FIG10_boundary_twist_spectral_flow.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    names.append(path.name)
    return names


def run_stage10(output_dir: Path, *, compact: bool = False) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    parity = run_pfaffian_parity_sweep()
    if compact:
        clean_scaling = finite_size_bott_scaling((4, 6, 8), chemical_potential=-2.0)
        disordered_scaling = finite_size_bott_scaling((4, 6), chemical_potential=-2.0,
                                                       disorder_amplitude=0.5, seeds=(11, 29))
        disorder = disorder_class_d_sweep((0.0, 1.0, 2.0, 3.0), seeds=(11, 29), nx=6, ny=6)
        critical_window = run_critical_window_finite_size_scan((4, 6), (3.5, 4.0), (11, 29))
        angles = np.linspace(0.0, 2*np.pi, 9)
        twist = boundary_twist_spectral_flow(6, 6, angles, direction="x", chemical_potential=-2.0)
    else:
        clean_scaling = finite_size_bott_scaling((4, 6, 8, 10, 12), chemical_potential=-2.0)
        disordered_scaling = finite_size_bott_scaling((4, 6, 8), chemical_potential=-2.0,
                                                       disorder_amplitude=0.5, seeds=(11, 29, 47))
        disorder = disorder_class_d_sweep(
            (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0),
            seeds=(11, 29, 47), nx=8, ny=8,
        )
        critical_window = run_critical_window_finite_size_scan()
        angles = np.linspace(0.0, 2*np.pi, 17)
        twist = boundary_twist_spectral_flow(8, 8, angles, direction="x", chemical_potential=-2.0)

    statistical_analysis = analyze_class_d_ensembles(critical_window["records"], n_resamples=3000)
    payload = {
        "release": "0.9.1",
        "model": "spinless square-lattice chiral p-wave class-D BdG",
        "pfaffian_parity_sweep": parity,
        "finite_size_clean": clean_scaling,
        "finite_size_disordered": disordered_scaling,
        "disorder_sweep": disorder,
        "critical_window_finite_size_scan": critical_window,
        "statistical_analysis": statistical_analysis,
        "boundary_twist_spectral_flow": twist,
        "validation_summary": {
            "pfaffian_fhs_parity_agreements": sum(r["parity_agreement"] for r in parity),
            "pfaffian_fhs_parity_count": len(parity),
            "twist_samples": len(twist["records"]),
            "twist_phs_max_residual": max(r["particle_hole_residual"] for r in twist["records"]),
            "twist_hermiticity_max_residual": max(r["hermiticity_residual"] for r in twist["records"]),
            "twist_two_pi_periodicity_residual": twist["two_pi_periodicity_relative_residual"],
            "disorder_samples": len(disorder["records"]),
            "disorder_defined_bott_samples": sum(r["bott_defined"] for r in disorder["records"]),
            "critical_window_samples": len(critical_window["records"]),
            "critical_window_defined_bott_samples": sum(r["bott_defined"] for r in critical_window["records"]),
            "statistical_ensemble_groups": len(statistical_analysis["summaries"]),
            "adjacent_size_crossing_pairs": len(statistical_analysis["adjacent_size_crossings"]),
        },
        "scientific_scope": (
            "Finite-size diagnostics on a non-interacting mean-field model. The Pfaffian product checks Chern parity "
            "for this two-band lattice model; twist scans are spectral-sensitivity diagnostics; IPR is a localization "
            "proxy only. No thermodynamic mobility-gap claim or material prediction is made."
        ),
    }
    write_csv(output_dir / "pfaffian_parity_sweep.csv", parity)
    write_csv(output_dir / "finite_size_clean.csv", clean_scaling["records"])
    write_csv(output_dir / "finite_size_disordered.csv", disordered_scaling["records"])
    write_csv(output_dir / "disorder_transition_sweep.csv", disorder["records"])
    write_csv(output_dir / "critical_window_finite_size.csv", critical_window["records"])
    write_csv(output_dir / "class_d_ensemble_statistics.csv", statistical_analysis["summaries"])
    write_csv(output_dir / "class_d_pairwise_crossings.csv", statistical_analysis["adjacent_size_crossings"])
    write_csv(output_dir / "boundary_twist_spectral_flow.csv", twist["records"])
    (output_dir / "stage10_validation.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    figures = create_figures(output_dir, payload)
    payload["figures"] = figures
    (output_dir / "stage10_validation.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage10"))
    parser.add_argument("--compact", action="store_true", help="run a faster smoke-scale study")
    args = parser.parse_args()
    result = run_stage10(args.output_dir, compact=args.compact)
    summary = result["validation_summary"]
    print(f"Pfaffian/FHS parity agreements: {summary['pfaffian_fhs_parity_agreements']}/{summary['pfaffian_fhs_parity_count']}")
    print(f"Boundary-twist samples: {summary['twist_samples']}; max PHS residual={summary['twist_phs_max_residual']:.3e}")
    print(f"Disorder samples with defined Bott index: {summary['disorder_defined_bott_samples']}/{summary['disorder_samples']}")
    print(f"Critical-window finite-size samples: {summary['critical_window_defined_bott_samples']}/{summary['critical_window_samples']}")
    print(f"Statistical ensemble groups: {summary['statistical_ensemble_groups']}; adjacent-size crossings: {summary['adjacent_size_crossing_pairs']}")
    print(f"Outputs written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
