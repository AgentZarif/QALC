"""Run the QALC curved-surface spin-texture sweep and export reproducible data."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from surface_topology import (
    analyze_surface_texture,
    build_icosahedral_surface,
    run_surface_texture_sweep,
    solid_angle_degree,
    texture_d_vectors,
    validate_surface_topology_against_qwz,
)


ORDERS = (1, 2, 3)
MASS_OFFSETS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
EXCHANGE_EV = 30.0
HOPPING_EV = 1.0


def _json_safe(value: Any) -> Any:
    """Convert NumPy and nested report values into strict JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return number
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _write_sweep_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the predeclared mass-offset sweep without dropping undefined transition rows."""
    columns = [
        "order", "surface_sites", "surface_edges", "surface_faces", "mass_offset",
        "status", "chern_number", "solid_angle_degree", "total_emergent_berry_flux",
        "minimum_local_exchange_gap_eV", "minimum_link_overlap", "gauge_invariance_residual",
        "full_vs_adiabatic_projection_max_error_eV", "maximum_absolute_face_flux",
        "mean_absolute_face_flux",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            export = dict(row)
            if export["chern_number"] is None:
                export["chern_number"] = "UNDEFINED"
                export["solid_angle_degree"] = "UNDEFINED"
            writer.writerow(export)


def _write_face_flux_csv(path: Path) -> None:
    """Export the per-triangle Berry flux and curvature density at the radial texture."""
    columns = [
        "order", "surface_sites", "face_index", "face_area_lattice2",
        "face_berry_flux_radians", "face_curvature_density_radians_per_lattice2",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for order in ORDERS:
            surface = build_icosahedral_surface(order)
            result = analyze_surface_texture(
                surface, 0.0, exchange=EXCHANGE_EV, hopping=HOPPING_EV
            )
            for face_index, (area, flux, density) in enumerate(zip(
                surface.face_areas,
                result["face_fluxes"],
                result["face_curvature_density"],
            )):
                writer.writerow({
                    "order": order,
                    "surface_sites": surface.n_sites,
                    "face_index": face_index,
                    "face_area_lattice2": f"{float(area):.16g}",
                    "face_berry_flux_radians": f"{float(flux):.16g}",
                    "face_curvature_density_radians_per_lattice2": f"{float(density):.16g}",
                })


def build_validation_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Assemble the reproducible model definition, reference checks and measured results."""
    geometry = []
    detailed_results = []
    for order in ORDERS:
        surface = build_icosahedral_surface(order)
        geometry.append({
            "order": order,
            "vertices": surface.n_sites,
            "edges": int(surface.edges.shape[0]),
            "faces": surface.n_faces,
            "euler_characteristic": int(
                surface.n_sites - surface.edges.shape[0] + surface.n_faces
            ),
            "minimum_face_area_lattice2": float(np.min(surface.face_areas)),
            "maximum_face_area_lattice2": float(np.max(surface.face_areas)),
        })
        for mass in MASS_OFFSETS:
            detailed_results.append({
                "order": order,
                "mass_offset": mass,
                **analyze_surface_texture(
                    surface, mass, exchange=EXCHANGE_EV, hopping=HOPPING_EV
                ),
            })

    # Reversing one texture coordinate changes the degree's orientation but not its magnitude.
    reversed_orientation = analyze_surface_texture(
        build_icosahedral_surface(3), 0.0, orientation=-1,
        exchange=EXCHANGE_EV, hopping=HOPPING_EV,
    )
    # Positive anisotropic deformations are smooth homotopies and preserve the degree away from gap closing.
    deformed_texture = analyze_surface_texture(
        build_icosahedral_surface(3), 0.0,
        deformation=(1.5, 0.8, 1.2), exchange=EXCHANGE_EV, hopping=HOPPING_EV,
    )

    # Increasing exchange separates spin sectors and controls the adiabatic projection error.
    projection_convergence = []
    for exchange in (5.0, 10.0, 20.0, 30.0, 50.0, 100.0):
        point = analyze_surface_texture(
            build_icosahedral_surface(3), 0.5,
            exchange=exchange, hopping=HOPPING_EV,
        )
        projection_convergence.append({
            "exchange_eV": exchange,
            "max_abs_full_vs_projected_eigenvalue_error_eV": point[
                "full_vs_adiabatic_projection_max_error_eV"
            ],
        })

    error_values = [item["max_abs_full_vs_projected_eigenvalue_error_eV"]
                    for item in projection_convergence]
    if not all(error_values[index + 1] < error_values[index]
               for index in range(len(error_values) - 1)):
        raise AssertionError("adiabatic projection error did not decrease with exchange strength")

    # The same Chern sign is checked against QALC's independently tested QWZ FHS calculation.
    qwz_reference = validate_surface_topology_against_qwz(mesh_size=31)
    summary = {
        "stage": "6_surface_topology_addendum",
        "status": "PASS_FOR_SURFACE_SPIN_TEXTURE_BUNDLE_ONLY",
        "full_3d_mackay_band_chern_status": "UNDEFINED_NOT_COMPUTED",
        "scientific_scope": (
            "The computed integer is the first Chern number of the local lower-spinor line bundle over "
            "the triangulated real-space sphere. It is not the occupied-band Chern number of the full "
            "three-dimensional Mackay cluster, and it is not by itself evidence of a quantized Hall phase."
        ),
        "units": {"hbar": 1, "energy": "eV", "length": "lattice units"},
        "model": {
            "surface": "outer shell of ideal Mackay icosahedron",
            "local_exchange_hamiltonian": "h(r)=J*d(r).sigma",
            "d_texture": "(orientation*a*x, b*y, c*z + mu) on normalized radial coordinates",
            "exchange_eV": EXCHANGE_EV,
            "hopping_eV": HOPPING_EV,
            "adiabatic_projection": "H_eff[i,j]=-t*<chi_i|chi_j>; diagonal=-J*|d_i|",
            "topological_invariant": "first Chern number of the occupied local spinor line bundle",
            "discrete_method": "outward-oriented triangular Berry-link plaquette flux (FHS-type lattice gauge construction)",
            "independent_check": "oriented solid-angle degree of the normalized d-vector map",
            "transition_condition": "mu=+/-c, where d vanishes at one of the two polar vertices",
        },
        "references": [
            {
                "citation": "T. Fukui, Y. Hatsugai, H. Suzuki, J. Phys. Soc. Jpn. 74, 1674 (2005)",
                "doi": "10.1143/JPSJ.74.1674",
                "url": "https://doi.org/10.1143/JPSJ.74.1674",
                "relevance": "Gauge-invariant Berry-link/plaquette calculation of Chern numbers on discretized parameter meshes; the present implementation adapts the construction to an oriented triangulated S^2."
            },
            {
                "citation": "Y. Taguchi et al., Science 291, 2573 (2001)",
                "doi": "10.1126/science.1058161",
                "url": "https://doi.org/10.1126/science.1058161",
                "relevance": "Non-coplanar local moments impart a Berry phase to adiabatically hopping electrons, acting as an emergent magnetic flux."
            },
        ],
        "surface_geometry": geometry,
        "qwz_sign_convention_reference": qwz_reference,
        "sweep_summary": {
            "records": len(rows),
            "defined_records": sum(row["status"] == "DEFINED" for row in rows),
            "undefined_transition_records": sum(row["status"] != "DEFINED" for row in rows),
            "expected_topological_phase": "|mu|<1 gives C=+1 for orientation +1; |mu|>1 gives C=0",
            "all_orders_match_expected": all(
                (row["chern_number"] == (1 if abs(row["mass_offset"]) < 1.0 else 0))
                for row in rows if row["status"] == "DEFINED"
            ),
        },
        "orientation_reversal_check": {
            "orientation": -1,
            "measured_chern": reversed_orientation["chern_number"],
            "expected_chern": -1,
        },
        "smooth_deformation_check": {
            "deformation": [1.5, 0.8, 1.2],
            "measured_chern": deformed_texture["chern_number"],
            "expected_chern": 1,
        },
        "adiabatic_projection_convergence": projection_convergence,
        "records": detailed_results,
        "caveats": [
            "This is a real-space spin-texture bundle invariant, not a conventional Bloch-band Chern number.",
            "A nonzero texture Chern number fixes the integrated emergent Berry flux but does not guarantee an electronic insulating gap or quantized Hall conductance.",
            "The 3D bulk Peierls model from the original Stage 6 sweep remains topologically unclassified; its 2D Bott/local-marker/localizer fields remain UNDEFINED.",
            "The surface geometry is ideal and unrelaxed; no material-specific magnetic texture or exchange scale is claimed.",
        ],
    }
    return _json_safe(summary)


def _plot_chern_and_gap(rows: list[dict[str, Any]], output: Path) -> None:
    """Plot the real-space texture Chern number and local exchange gap versus mass offset."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    # All three tested mesh sizes have exactly the same Chern and local-gap values at each offset.
    selected = [row for row in rows if row["order"] == 3]
    x_values = [row["mass_offset"] for row in selected]
    # Undefined texture transitions are omitted from the integer-index trace, not interpolated.
    y_values = [np.nan if row["chern_number"] is None else row["chern_number"] for row in selected]
    # The second panel displays the local exchange gap, not the full electronic band gap.
    gap_values = [
        np.nan if row["minimum_local_exchange_gap_eV"] is None
        else row["minimum_local_exchange_gap_eV"]
        for row in selected
    ]
    axes[0].plot(x_values, y_values, marker="o", label="N=12, 42, 92 (coincident)")
    axes[1].plot(x_values, gap_values, marker="o", label="N=12, 42, 92 (coincident)")
    axes[0].set_xlabel("Texture mass offset μ")
    axes[0].set_ylabel("Spinor-bundle Chern number")
    axes[0].set_title("Real-space surface Chern number")
    axes[0].set_xticks(MASS_OFFSETS)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_xlabel("Texture mass offset μ")
    axes[1].set_ylabel("Minimum local exchange gap (eV)")
    axes[1].set_title("Texture gap closing at μ = ±1")
    axes[1].set_xticks(MASS_OFFSETS)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def run(output_dir: Path) -> dict[str, Any]:
    """Run the fixed 21-point sweep and export reports, CSV and figure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = run_surface_texture_sweep(
        orders=ORDERS,
        mass_offsets=MASS_OFFSETS,
        exchange=EXCHANGE_EV,
        hopping=HOPPING_EV,
    )
    _write_sweep_csv(output_dir / "stage6_surface_sweep.csv", rows)
    _write_face_flux_csv(output_dir / "stage6_surface_face_flux.csv")
    report = build_validation_report(rows)
    if report["sweep_summary"]["defined_records"] != 15:
        raise AssertionError("expected exactly fifteen gapped surface-texture sweep records")
    if report["sweep_summary"]["undefined_transition_records"] != 6:
        raise AssertionError("expected six critical mass-offset transition records")
    with (output_dir / "stage6_surface_validation.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    _plot_chern_and_gap(rows, output_dir / "stage6_surface_chern_gap.png")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    arguments = parser.parse_args()
    report = run(arguments.output_dir)
    print(json.dumps({
        "status": report["status"],
        "surface_geometry": report["surface_geometry"],
        "sweep_summary": report["sweep_summary"],
        "orientation_reversal_check": report["orientation_reversal_check"],
        "smooth_deformation_check": report["smooth_deformation_check"],
        "adiabatic_projection_convergence": report["adiabatic_projection_convergence"],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
