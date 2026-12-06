"""Stage 11: finite-ensemble uncertainty audit for class-D disorder data.

Example:
    python stage11_statistical_audit.py \
      --input data/stage10_critical_window_finite_size.csv \
      --output-dir outputs/stage11 --resamples 3000

This performs a post-processing statistical audit of realization-level data;
it does not rerun the Hamiltonian simulations or infer a thermodynamic phase
boundary from the small finite-size ensemble.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qalc_statistics import analyze_class_d_ensembles


def read_records(path: Path) -> list[dict]:
    records = []
    with path.open(newline="", encoding="utf-8") as stream:
        for line_number, raw in enumerate(csv.DictReader(stream), start=2):
            try:
                defined = str(raw["bott_defined"]).strip().lower() == "true"
                records.append({
                    "linear_size": int(raw["linear_size"]),
                    "disorder_amplitude": float(raw["disorder_amplitude"]),
                    "seed": int(raw["seed"]),
                    "bott_defined": defined,
                    "bott_index": int(raw["bott_index"]) if defined else None,
                    "minimum_positive_energy": float(raw["minimum_positive_energy"]),
                })
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid CSV row at line {line_number}: {exc}") from exc
    if not records:
        raise ValueError("Input CSV contains no data rows")
    return records


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})


def create_figures(output_dir: Path, analysis: dict) -> list[str]:
    names = []
    summaries = analysis["summaries"]
    sizes = sorted({int(row["linear_size"]) for row in summaries})
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for size in sizes:
        group = sorted((r for r in summaries if r["linear_size"] == size), key=lambda r: r["disorder_amplitude"])
        x = np.asarray([r["disorder_amplitude"] for r in group], dtype=float)
        y = np.asarray([
            np.nan if r["nontrivial_fraction_conditional_on_defined"] is None
            else r["nontrivial_fraction_conditional_on_defined"] for r in group
        ], dtype=float)
        low = np.asarray([
            np.nan if r["nontrivial_fraction_wilson_ci"] is None
            else r["nontrivial_fraction_wilson_ci"][0] for r in group
        ], dtype=float)
        high = np.asarray([
            np.nan if r["nontrivial_fraction_wilson_ci"] is None
            else r["nontrivial_fraction_wilson_ci"][1] for r in group
        ], dtype=float)
        valid = np.isfinite(y) & np.isfinite(low) & np.isfinite(high)
        if np.any(valid):
            ax.errorbar(x[valid], y[valid], yerr=np.vstack((np.maximum(0.0, y[valid] - low[valid]), np.maximum(0.0, high[valid] - y[valid]))),
                        marker="o", capsize=3, label=f"L={size}")
    ax.set(xlabel="Uniform onsite-disorder half-width W [t]",
           ylabel="Nontrivial Bott fraction (Bott ≠ 0; conditional on defined)",
           ylim=(-0.05, 1.05), title="Disorder ensemble fractions with Wilson 95% intervals")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "FIG12_disorder_fraction_uncertainty.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    names.append(path.name)

    crossings = analysis["adjacent_size_crossings"]
    valid_crossings = [row for row in crossings if row["bootstrap_crossing_median_conditional"] is not None]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    if valid_crossings:
        x = np.arange(len(valid_crossings))
        y = np.asarray([r["bootstrap_crossing_median_conditional"] for r in valid_crossings], dtype=float)
        lo = np.asarray([r["bootstrap_crossing_percentile_ci_conditional"][0] for r in valid_crossings], dtype=float)
        hi = np.asarray([r["bootstrap_crossing_percentile_ci_conditional"][1] for r in valid_crossings], dtype=float)
        ax.errorbar(x, y, yerr=np.vstack((y - lo, hi - y)), fmt="o", capsize=4)
        ax.set_xticks(x, [f"L={r['size_a']} vs {r['size_b']}" for r in valid_crossings])
    else:
        ax.text(0.5, 0.5, "No bootstrap crossings in selected bracket", ha="center", va="center",
                transform=ax.transAxes)
    ax.set(ylabel="Interpolated disorder crossing W [t]",
           title="Adjacent-size crossing bootstrap (conditional intervals; see CSV for detection rates)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "FIG13_pairwise_crossing_bootstrap.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    names.append(path.name)
    return names


def run_audit(input_path: Path, output_dir: Path, *, resamples: int = 3000) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = read_records(input_path)
    analysis = analyze_class_d_ensembles(records, n_resamples=resamples)
    payload = {
        "release": "0.9.1",
        "input_file": input_path.name,
        "input_record_count": len(records),
        "analysis": analysis,
        "classification_correction": (
            "Nontrivial means any defined nonzero Bott index, including +1 and -1. "
            "The prior Stage 10 table counted +1 only; the audit keeps both signs and undefined outcomes separate."
        ),
        "limitations": [
            "Wilson intervals quantify binomial realization uncertainty at each finite (L,W) point.",
            "Gap intervals use realization-level percentile bootstrap and assume sampled disorder realizations are independent.",
            "Pairwise crossing intervals are conditional on a crossing being present in the matched-seed bootstrap replicate.",
            "Crossing detection rates and conditional intervals are finite-size diagnostics, not thermodynamic critical-point confidence intervals.",
            "The analysis does not establish a mobility gap, localization transition, universality class, or critical exponent.",
        ],
    }
    payload["figures"] = create_figures(output_dir, analysis)
    (output_dir / "qalc_0.9.1_statistical_audit.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_rows(output_dir / "disorder_ensemble_summary.csv", analysis["summaries"])
    write_rows(output_dir / "pairwise_crossing_bootstrap.csv", analysis["adjacent_size_crossings"])
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/stage10_critical_window_finite_size.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage11"))
    parser.add_argument("--resamples", type=int, default=3000)
    args = parser.parse_args()
    payload = run_audit(args.input, args.output_dir, resamples=args.resamples)
    print(f"Input realization records: {payload['input_record_count']}")
    print(f"Finite-ensemble groups summarized: {len(payload['analysis']['summaries'])}")
    for row in payload["analysis"]["adjacent_size_crossings"]:
        print(f"L={row['size_a']} vs {row['size_b']}: observed crossing={row['observed_linear_crossing']}; "
              f"bootstrap detection={row['crossing_detection_fraction']:.3f}")
    print(f"Outputs: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
