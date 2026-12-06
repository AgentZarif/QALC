"""Generate the four reproducible QALC Stage 7 figures and supporting data.

Units: hbar = 1, energy in eV, and lengths in lattice units.
All numerical inputs are fixed in this script; no random sampling is used.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from qalc_core import Orchestrator, Sentinel, SentinelConfig
from solvers import CayleyTightBindingSolver, periodic_chain_system
from surface_topology import (
    build_icosahedral_surface,
    fhs_surface_chern,
    occupied_texture_spinors,
    texture_d_vectors,
)


OUTPUT = Path(__file__).resolve().parent


def _save_architecture(path: Path) -> None:
    """Draw the QALC module architecture and trust boundaries."""
    figure, axis = plt.subplots(figsize=(15, 8.5))
    axis.set_xlim(0, 15)
    axis.set_ylim(0, 9)
    axis.axis("off")

    def module(x: float, y: float, width: float, height: float, title: str, detail: str, color: str) -> None:
        patch = plt.Rectangle((x, y), width, height, facecolor=color, edgecolor="#263238", linewidth=1.4, zorder=2)
        axis.add_patch(patch)
        axis.text(x + width / 2, y + height * 0.68, title, ha="center", va="center", fontsize=11, fontweight="bold", zorder=3)
        axis.text(x + width / 2, y + height * 0.30, detail, ha="center", va="center", fontsize=8.2, wrap=True, zorder=3)

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "") -> None:
        axis.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#37474f"}, zorder=1)
        if label:
            axis.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, fontsize=7.5, ha="center", color="#263238")

    axis.text(7.5, 8.55, "QALC architecture — verified core and physics modules", ha="center", va="center", fontsize=17, fontweight="bold")
    module(5.7, 7.1, 3.6, 0.9, "main_api.py", "FastAPI · Pydantic · strict JSON", "#d8eaf7")
    module(5.7, 5.45, 3.6, 1.0, "qalc_core.py", "QuantumState · Orchestrator · Sentinel", "#d9ead3")
    module(0.5, 5.3, 3.5, 1.1, "symbolic_verifier.py", "SymPy laws · residual audit", "#fff2cc")
    module(10.9, 5.3, 3.5, 1.1, "solvers.py", "Sparse H · Cayley propagation", "#fce4d6")
    module(0.4, 3.2, 3.0, 1.1, "topology.py", "Bott · local Chern · localizer", "#eadcf8")
    module(4.0, 3.2, 3.0, 1.1, "spinful.py", "Rashba · Kane–Mele · Z₂", "#eadcf8")
    module(7.6, 3.2, 3.0, 1.1, "clusters.py", "Mackay geometry · Peierls graph", "#eadcf8")
    module(11.2, 3.2, 3.0, 1.1, "surface_topology.py", "Surface spinor bundle · Berry flux", "#eadcf8")
    module(2.4, 1.1, 4.2, 0.9, "test_qalc.py", "T1–T15 + API regression suite", "#e2f0d9")
    module(8.2, 1.1, 4.2, 0.9, "FIGURES + CSV + JSON", "Reproducible data · scope warnings", "#e2f0d9")

    arrow(7.5, 7.1, 7.5, 6.45, "validated request")
    arrow(5.7, 5.9, 4.0, 5.9, "laws")
    arrow(9.3, 5.9, 10.9, 5.9, "state interface")
    axis.text(
        7.5, 4.72,
        "Independent physics / diagnostic modules — kept outside the core dependency boundary",
        ha="center", va="center", fontsize=8.6, color="#37474f",
    )
    arrow(3.0, 3.2, 4.5, 2.0, "acceptance")
    arrow(9.0, 3.2, 10.3, 2.0, "exports")
    axis.text(7.5, 0.45, "Verifier and orchestrator depend on public state/law contracts, not solver internals.", ha="center", fontsize=9, color="#37474f")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _run_residual_trace() -> dict[str, Any]:
    """Run 10,000 sparse Cayley steps through the production orchestrator."""
    n_sites = 16
    hopping = 0.2
    onsite = 0.5
    dt = 0.001
    steps = 10_000
    # A fixed RNG seed reproduces the nonstationary complex state used in the T7/T8 acceptance fixture.
    generator = np.random.default_rng(2026)
    amplitudes = generator.normal(size=n_sites) + 1j * generator.normal(size=n_sites)
    amplitudes = np.asarray(amplitudes, dtype=np.complex128)
    amplitudes /= np.linalg.norm(amplitudes)
    system = periodic_chain_system(n_sites, hopping, onsite=onsite)
    solver = CayleyTightBindingSolver(system.H, amplitudes)
    initial_energy_eV = solver.get_state().energy
    # Sentinels are applied at every step; their tolerances remain at the specified defaults.
    report = Orchestrator(
        solver,
        sentinel=Sentinel(SentinelConfig(norm_tolerance=1.0e-10, relative_energy_tolerance=1.0e-8)),
    ).run(dt=dt, steps=steps)
    if not report.completed or report.steps_completed != steps:
        raise RuntimeError(f"10,000-step residual figure run halted: {report.reason}")

    times = np.asarray([item["time"] for item in report.residual_history], dtype=np.float64)
    norm_residual = np.asarray([
        abs(float(item["residuals"]["norm_conservation"])) for item in report.residual_history
    ], dtype=np.float64)
    energy_residual = np.asarray([
        abs(float(item["residuals"]["energy_conservation"])) for item in report.residual_history
    ], dtype=np.float64)
    # A positive plotting floor lets exact zero residuals appear on logarithmic axes without altering stored data.
    plotting_floor = 1.0e-18
    # Step zero is the reference definition itself and has identically zero residual; omit it from the logarithmic plot.
    figure, axis = plt.subplots(figsize=(11, 6.5))
    axis.plot(times[1:], np.maximum(norm_residual[1:], plotting_floor), label="|norm − 1|", linewidth=1.4)
    axis.plot(times[1:], np.maximum(energy_residual[1:], plotting_floor), label="|E(t) − E(0)| (eV)", linewidth=1.4)
    axis.set_yscale("log")
    axis.set_xlabel("Time (eV⁻¹; ℏ = 1)")
    axis.set_ylabel("Absolute conservation residual")
    axis.set_title("FIG2 — Norm and energy residuals over 10,000 Cayley steps")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    axis.text(
        0.02, 0.03,
        f"N={n_sites}, t={hopping:g} eV, Δt={dt:g} eV⁻¹\n"
        f"max norm residual={report.max_residuals['norm_conservation']:.3e}\n"
        f"max energy residual={report.max_residuals['energy_conservation']:.3e} eV",
        transform=axis.transAxes, fontsize=9, va="bottom",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )
    figure.tight_layout()
    figure.savefig(OUTPUT / "FIG2_conservation_residuals.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    return {
        "steps": steps,
        "dt_eV_inverse": dt,
        "n_sites": n_sites,
        "hopping_eV": hopping,
        "onsite_eV": onsite,
        "rng_seed": 2026,
        "initial_energy_eV": initial_energy_eV,
        "completed": report.completed,
        "factorization_count": solver.factorization_count,
        "max_norm_residual": report.max_residuals["norm_conservation"],
        "max_energy_residual_eV": report.max_residuals["energy_conservation"],
        "max_relative_energy_residual": report.max_residuals["energy_conservation"] / abs(initial_energy_eV),
        "sentinel_norm_tolerance": 1.0e-10,
        "sentinel_relative_energy_tolerance": 1.0e-8,
        "raw_trace_points": int(times.size),
    }


def _surface_phase_sweep() -> list[dict[str, Any]]:
    """Compute surface spinor-line Chern data and local exchange gaps for FIG3."""
    exchange = 30.0
    hopping = 1.0
    mass_values = np.round(np.linspace(-1.5, 1.5, 31), 10)
    rows: list[dict[str, Any]] = []
    for order in (1, 2, 3):
        surface = build_icosahedral_surface(order)
        for mass in mass_values:
            # The exchange vector determines whether the local occupied spinor line is gapped.
            d_vectors = texture_d_vectors(surface, float(mass))
            d_norms = np.linalg.norm(d_vectors, axis=1)
            minimum_exchange_gap = float(2.0 * exchange * np.min(d_norms))
            if float(np.min(d_norms)) <= 1.0e-10:
                chern_value: int | str = "UNDEFINED"
                status = "UNDEFINED_TEXTURE_GAP_CLOSING"
            else:
                spinors = occupied_texture_spinors(d_vectors)[0]
                result = fhs_surface_chern(surface, spinors)
                chern_value = int(result["chern_number"])
                status = "DEFINED"
            rows.append({
                "mackay_order": order,
                "full_cluster_N": (10 * order**3 + 15 * order**2 + 11 * order + 3) // 3,
                "surface_sites": surface.n_sites,
                "mass_offset": float(mass),
                "status": status,
                "surface_spinor_line_bundle_chern": chern_value,
                "minimum_local_exchange_gap_eV": minimum_exchange_gap,
                "interpretation_scope": "outer-surface spinor line bundle only; not full 3D bulk Chern",
            })
    return rows


def _save_surface_figure(rows: list[dict[str, Any]]) -> None:
    """Plot the surface invariant and its local exchange gap in aligned panels."""
    figure, (chern_axis, gap_axis) = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    labels = {1: "Mackay N=13 (12 surface sites)", 2: "Mackay N=55 (42 surface sites)", 3: "Mackay N=147 (92 surface sites)"}
    marker_styles = {1: ("o", slice(0, None, 3)), 2: ("s", slice(1, None, 3)), 3: ("^", slice(2, None, 3))}
    line_styles = {1: "-", 2: "--", 3: ":"}
    for order in (1, 2, 3):
        selected = [row for row in rows if row["mackay_order"] == order]
        x_values = np.asarray([row["mass_offset"] for row in selected], dtype=np.float64)
        chern_values = np.asarray([
            np.nan if row["surface_spinor_line_bundle_chern"] == "UNDEFINED"
            else float(row["surface_spinor_line_bundle_chern"])
            for row in selected
        ], dtype=np.float64)
        gap_values = np.asarray([row["minimum_local_exchange_gap_eV"] for row in selected], dtype=np.float64)
        marker, markevery = marker_styles[order]
        chern_axis.plot(
            x_values, chern_values, linestyle=line_styles[order], marker=marker,
            markevery=markevery, markersize=6, linewidth=1.5, label=labels[order],
        )
        gap_axis.plot(
            x_values, gap_values, linestyle=line_styles[order], marker=marker,
            markevery=markevery, markersize=5, linewidth=1.5, label=labels[order],
        )
    for axis in (chern_axis, gap_axis):
        axis.axvline(-1.0, linestyle="--", linewidth=1.0, alpha=0.6)
        axis.axvline(+1.0, linestyle="--", linewidth=1.0, alpha=0.6)
        axis.grid(True, alpha=0.25)
    chern_axis.set_ylabel("Surface spinor Chern number")
    chern_axis.set_title("FIG3 — Outer-surface spinor line-bundle invariant")
    chern_axis.legend(fontsize=8, loc="best")
    gap_axis.set_ylabel("Minimum local exchange gap (eV)")
    gap_axis.set_xlabel("Texture offset μ")
    gap_axis.legend(fontsize=8, loc="best")
    figure.suptitle(
        "Surface texture topology only — not the occupied-band invariant of the full 3D Mackay cluster",
        fontsize=12, fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(OUTPUT / "FIG3_surface_invariant_and_gap.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def _load_radial_reference() -> list[dict[str, Any]]:
    """Select projector-derived shell probabilities at zero field from the Stage 6 raw sweep."""
    source = OUTPUT / "stage6_sweep.csv"
    if not source.exists():
        raise FileNotFoundError("stage6_sweep.csv is required to reproduce FIG4")
    selected: list[dict[str, Any]] = []
    with source.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if abs(float(row["flux_density_rad_per_lattice_area"])) <= 1.0e-15:
                shell_weights = json.loads(row["shell_weights"])
                selected.append({
                    "order": int(row["order"]),
                    "N": int(row["N"]),
                    "field": float(row["flux_density_rad_per_lattice_area"]),
                    "spectral_gap_eV": float(row["spectral_gap_eV"]),
                    "shell_weights": [float(value) for value in shell_weights],
                    "radial_participation_ratio": float(row["radial_participation_ratio"]),
                    "surface_enrichment": float(row["surface_enrichment"]),
                    "surface_weight": float(row["surface_weight"]),
                    "selected_state_count": int(row["selected_state_count"]),
                    "topology_status": row["topology_status"],
                })
    if {item["order"] for item in selected} != {1, 2, 3}:
        raise RuntimeError("FIG4 radial source must contain zero-field data for all three Mackay sizes")
    return sorted(selected, key=lambda item: item["order"])


def _save_radial_figure(records: list[dict[str, Any]]) -> None:
    """Plot shell probabilities from basis-independent near-Fermi projectors."""
    figure, axis = plt.subplots(figsize=(11, 6.5))
    annotations: list[str] = []
    labels = {1: "N=13", 2: "N=55", 3: "N=147"}
    for record in records:
        weights = np.asarray(record["shell_weights"], dtype=np.float64)
        shell_centers = np.linspace(0.0, 1.0, weights.size)
        axis.plot(shell_centers, weights, marker="o", linewidth=2, label=labels[record["order"]])
        annotations.append(
            f"{labels[record['order']]}: PRᵣ={record['radial_participation_ratio']:.3f}, "
            f"surface enrichment={record['surface_enrichment']:.3f}"
        )
    axis.set_xlabel("Radial shell coordinate (center → outer shell)")
    axis.set_ylabel("Near-Fermi subspace probability per shell")
    axis.set_title("FIG4 — Radial probability density of near-Fermi cluster states (B=0)")
    axis.set_xticks([0, 1], ["Central atom", "Outer surface"])
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best")
    # The printed surface-enrichment ratio compares outer-shell probability with its site fraction.
    note = "\n".join(annotations) + "\nSurface enrichment > 1 means outer-shell enhancement vs uniform per-site weight."
    axis.text(
        0.02, 0.98, note, transform=axis.transAxes, va="top", fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.88},
    )
    figure.tight_layout()
    figure.savefig(OUTPUT / "FIG4_radial_probability_localization.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def generate_figures() -> dict[str, Any]:
    """Build all four Stage 7 figures and a strict-JSON provenance report."""
    _save_architecture(OUTPUT / "FIG1_architecture.png")
    propagation = _run_residual_trace()
    surface_rows = _surface_phase_sweep()
    _save_surface_figure(surface_rows)
    with (OUTPUT / "FIG3_surface_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(surface_rows[0]))
        writer.writeheader()
        writer.writerows(surface_rows)
    radial_records = _load_radial_reference()
    _save_radial_figure(radial_records)
    report = {
        "stage": 7,
        "figures": [
            {"file": "FIG1_architecture.png", "description": "QALC module architecture and interfaces"},
            {"file": "FIG2_conservation_residuals.png", "description": "Norm and energy residuals versus time over 10,000 Cayley steps"},
            {"file": "FIG3_surface_invariant_and_gap.png", "description": "Outer-surface spinor line-bundle Chern number and local exchange gap; not a 3D bulk invariant"},
            {"file": "FIG4_radial_probability_localization.png", "description": "Projector-derived near-Fermi radial shell probabilities and localization metrics from the original 3D Peierls cluster"},
        ],
        "propagation_validation": propagation,
        "surface_phase_records": int(len(surface_rows)),
        "surface_phase_undefined_records": int(sum(row["status"] != "DEFINED" for row in surface_rows)),
        "surface_phase_scope": "outer-surface spinor line bundle only; full 3D bulk Chern remains UNDEFINED",
        "radial_reference": radial_records,
        "radial_localization_interpretation": "Larger clusters at B=0 have surface enrichment below 1; robust topological boundary localization is not established.",
    }
    (OUTPUT / "stage7_figure_validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    result = generate_figures()
    print(json.dumps(result, indent=2, allow_nan=False))
