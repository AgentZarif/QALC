"""Stage 12: QR-stabilized quasi-1D transfer-matrix localization study.

Example (low-memory default):
    python stage12_transfer_matrix.py --output-dir data/stage12 --iterations 1500 --burn-in 200

The script evaluates a finite set of strip widths and disorder amplitudes. It
is a finite-width localization study, not a thermodynamic 2D phase-boundary fit.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qalc_transfer_matrix import (
    chiral_pwave_transfer_matrix_lyapunov,
    clean_strip_bloch_gap,
    quasi1d_localization_sweep,
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _figures(output_dir: Path, result: dict) -> list[str]:
    summaries = result["summaries"]
    widths = sorted({int(row["transverse_width"]) for row in summaries})
    disorders = sorted({float(row["disorder_amplitude"]) for row in summaries})
    outputs = []

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for width in widths:
        rows = [row for row in summaries if int(row["transverse_width"]) == width]
        rows.sort(key=lambda row: float(row["disorder_amplitude"]))
        x = np.asarray([row["disorder_amplitude"] for row in rows], dtype=float)
        y = np.asarray([
            np.nan if row["mean_normalized_localization_length"] is None
            else row["mean_normalized_localization_length"] for row in rows
        ], dtype=float)
        err = np.asarray([
            0.0 if row["se_normalized_localization_length"] is None
            else row["se_normalized_localization_length"] for row in rows
        ], dtype=float)
        ax.errorbar(x, y, yerr=err, marker="o", capsize=3, label=f"width M={width}")
    ax.set_yscale("log")
    ax.set_xlabel("Onsite disorder amplitude W [t]")
    ax.set_ylabel(r"Normalized quasi-1D localization length $\xi_M/M$ (log scale)")
    ax.set_title("Stage 12: transfer-matrix localization-length sweep")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "FIG14_transfer_matrix_normalized_localization.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    outputs.append(path.name)

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for width in widths:
        rows = [row for row in summaries if int(row["transverse_width"]) == width]
        rows.sort(key=lambda row: float(row["disorder_amplitude"]))
        x = np.asarray([row["disorder_amplitude"] for row in rows], dtype=float)
        y = np.asarray([
            np.nan if row["mean_smallest_positive_lyapunov_exponent"] is None
            else row["mean_smallest_positive_lyapunov_exponent"] for row in rows
        ], dtype=float)
        err = np.asarray([
            0.0 if row["se_smallest_positive_lyapunov_exponent"] is None
            else row["se_smallest_positive_lyapunov_exponent"] for row in rows
        ], dtype=float)
        ax.errorbar(x, y, yerr=err, marker="s", capsize=3, label=f"width M={width}")
    ax.set_xlabel("Onsite disorder amplitude W [t]")
    ax.set_ylabel(r"Smallest positive Lyapunov exponent $\gamma_{min}$")
    ax.set_title("Stage 12: inverse localization-length estimates")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "FIG15_transfer_matrix_lyapunov_exponents.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    outputs.append(path.name)
    return outputs



def _convergence_probe(output_dir: Path, *, base_iterations: int, burn_in: int) -> tuple[list[dict], list[dict], str]:
    """Check QR-length convergence for the narrow-gap M=4 strip.

    The same seeded random stream is used at each iteration length, so shorter
    runs are prefixes of longer runs. This is a numerical convergence check,
    not a statistical thermodynamic-size extrapolation.
    """
    iteration_counts = tuple(sorted({max(500, int(base_iterations)),
                                     max(1000, 2 * int(base_iterations)),
                                     max(2000, 4 * int(base_iterations))}))
    disorders = (0.0, 0.5, 1.0)
    seeds = (11, 29, 47)
    records = []
    for disorder in disorders:
        for seed in seeds:
            for count in iteration_counts:
                result = chiral_pwave_transfer_matrix_lyapunov(
                    4, hopping=1.0, chemical_potential=-1.5, pairing=0.5,
                    energy=0.0, disorder_amplitude=disorder, seed=seed,
                    iterations=count, burn_in=max(100, int(burn_in)),
                )
                records.append({
                    "transverse_width": 4,
                    "disorder_amplitude": disorder,
                    "seed": seed,
                    "iterations": count,
                    "smallest_positive_lyapunov_exponent": result["smallest_positive_lyapunov_exponent"],
                    "normalized_localization_length_xi_over_width": result["normalized_localization_length_xi_over_width"],
                    "zero_energy_exponent_pairing_residual": result["zero_energy_exponent_pairing_residual"],
                })
    summaries = []
    for disorder in disorders:
        for count in iteration_counts:
            group = [row for row in records
                     if row["disorder_amplitude"] == disorder and row["iterations"] == count]
            values = np.asarray([row["smallest_positive_lyapunov_exponent"] for row in group], dtype=float)
            summaries.append({
                "transverse_width": 4,
                "disorder_amplitude": disorder,
                "iterations": count,
                "sample_count": len(group),
                "mean_smallest_positive_lyapunov_exponent": float(np.mean(values)),
                "sd_smallest_positive_lyapunov_exponent": float(np.std(values, ddof=1)),
                "se_smallest_positive_lyapunov_exponent": float(np.std(values, ddof=1) / np.sqrt(values.size)),
            })
    _write_csv(output_dir / "transfer_matrix_convergence_realizations.csv", records)
    _write_csv(output_dir / "transfer_matrix_convergence_summary.csv", summaries)

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for disorder in disorders:
        rows = [row for row in summaries if row["disorder_amplitude"] == disorder]
        rows.sort(key=lambda row: row["iterations"])
        x = np.asarray([row["iterations"] for row in rows], dtype=float)
        y = np.asarray([row["mean_smallest_positive_lyapunov_exponent"] for row in rows], dtype=float)
        err = np.asarray([row["se_smallest_positive_lyapunov_exponent"] for row in rows], dtype=float)
        ax.errorbar(x, y, yerr=err, marker="o", capsize=3, label=f"W={disorder:g}")
    ax.set_xscale("log")
    ax.set_xlabel("QR production slices")
    ax.set_ylabel(r"Mean smallest positive Lyapunov exponent $\gamma_{min}$")
    ax.set_title("Stage 12: transfer-length convergence, M=4")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "FIG16_transfer_matrix_iteration_convergence.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return records, summaries, path.name

def run_stage12(
    output_dir: Path,
    *,
    widths: tuple[int, ...] = (1, 2, 3, 4),
    disorders: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0),
    seeds: tuple[int, ...] = (11, 29, 47),
    iterations: int = 1500,
    burn_in: int = 200,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    result = quasi1d_localization_sweep(
        widths=widths,
        disorder_amplitudes=disorders,
        seeds=seeds,
        hopping=1.0,
        chemical_potential=-1.5,
        pairing=0.5,
        energy=0.0,
        iterations=iterations,
        burn_in=burn_in,
    )
    json_path = output_dir / "qalc_0.9.2_stage12_transfer_matrix.json"
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_csv(output_dir / "transfer_matrix_realizations.csv", result["records"])
    _write_csv(output_dir / "transfer_matrix_width_disorder_summary.csv", result["summaries"])
    figures = _figures(output_dir, result)
    convergence_records, convergence_summaries, convergence_figure = _convergence_probe(
        output_dir, base_iterations=iterations, burn_in=burn_in
    )
    figures.append(convergence_figure)
    clean_strip_gaps = [clean_strip_bloch_gap(width, chemical_potential=-1.5, mesh_size=4001)
                        for width in widths]
    (output_dir / "clean_strip_band_gaps.json").write_text(
        json.dumps(clean_strip_gaps, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    # Separate exact clean 1D benchmark: the transfer exponents must match the
    # known Kitaev-chain zero-energy decay factor at mu=0, t=1, Delta=1/2.
    analytic = chiral_pwave_transfer_matrix_lyapunov(
        1, hopping=1.0, chemical_potential=0.0, pairing=0.5,
        energy=0.0, disorder_amplitude=0.0, seed=1,
        iterations=max(500, iterations), burn_in=max(50, burn_in),
    )
    expected_gamma = 0.5 * float(np.log(3.0))
    analytic_error = abs(float(analytic["smallest_positive_lyapunov_exponent"]) - expected_gamma)
    validation = {
        "release": "0.9.2",
        "stage": "12",
        "realization_count": len(result["records"]),
        "summary_group_count": len(result["summaries"]),
        "convergence_probe_realization_count": len(convergence_records),
        "convergence_probe_summary_count": len(convergence_summaries),
        "clean_strip_band_gaps": clean_strip_gaps,
        "widths": list(widths),
        "disorder_amplitudes": list(disorders),
        "seeds": list(seeds),
        "iterations_per_realization": iterations,
        "burn_in_per_realization": burn_in,
        "analytic_kitaev_chain_gamma": expected_gamma,
        "measured_kitaev_chain_gamma": analytic["smallest_positive_lyapunov_exponent"],
        "analytic_kitaev_chain_absolute_error": analytic_error,
        "max_zero_energy_exponent_pairing_residual": max(
            row["zero_energy_exponent_pairing_residual"] or 0.0 for row in result["records"] + convergence_records
        ),
        "figures": figures,
        "scope": "finite-width quasi-1D diagnostics; not a 2D thermodynamic transition claim",
    }
    (output_dir / "qalc_0.9.2_stage12_validation.json").write_text(
        json.dumps(validation, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/stage12"))
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--burn-in", type=int, default=200)
    args = parser.parse_args()
    report = run_stage12(args.output_dir, iterations=args.iterations, burn_in=args.burn_in)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
