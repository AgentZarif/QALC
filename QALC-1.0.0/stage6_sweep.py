"""QALC Stage 6: reproducible magnetic sweep on Mackay icosahedral clusters.

The Stage 6 geometry is three-dimensional.  QALC's validated Bott index,
Bianco--Resta local Chern marker, and class-A spectral localizer are 2D
constructions, so they are explicitly reported as UNDEFINED for these full
3D clusters.  A planar projection is not substituted for a valid 3D invariant.

The sweep therefore measures what is well-defined here: the finite-cluster
Fermi gap, the spinless time-reversal-breaking Peierls response, and radial
localization of the near-Fermi spectral subspace.  The Peierls field is not
claimed to be a Haldane mass or a topological invariant.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import linalg

from clusters import (
    MackayIcosahedron,
    build_mackay_icosahedron,
    build_peierls_hamiltonian,
    mackay_magic_number,
    time_reversal_breaking_residual,
    time_reversal_conjugation_residual,
)


_FLOAT = np.float64
_TOPOLOGY_UNDEFINED = "UNDEFINED"
_TOPOLOGY_REASON = (
    "The full Mackay cluster is a finite three-dimensional class-A graph. "
    "QALC's current Bott, Bianco-Resta local Chern marker, and spectral "
    "localizer are implemented as 2D diagnostics. Stable 3D class A has no "
    "strong integer invariant; weak Chern numbers require periodic 2D "
    "subtori, which this finite cluster lacks. Special Hopf or crystalline "
    "invariants require additional Hamiltonian and symmetry constraints "
    "that this one-orbital Peierls model does not specify. Dropping z would "
    "produce a projection-dependent 2D diagnostic, not a 3D invariant."
)


def _finite_scalar(value: float, name: str) -> float:
    """Convert a scalar sweep parameter and reject NaN or infinity."""
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _fermi_gap(
    eigenvalues: NDArray[np.float64],
    fermi_energy: float,
    *,
    gap_tolerance: float,
) -> tuple[float | None, float]:
    """Return the occupied/unoccupied separation and nearest Fermi distance."""
    # The sorted spectrum identifies the last level below and first level above the fixed Fermi energy.
    insertion = int(np.searchsorted(eigenvalues, fermi_energy, side="left"))
    nearest_distance = float(np.min(np.abs(eigenvalues - fermi_energy)))
    if insertion == 0 or insertion == eigenvalues.size:
        return None, nearest_distance

    # The spectral gap is the distance between the closest occupied and empty levels.
    gap = float(eigenvalues[insertion] - eigenvalues[insertion - 1])
    if gap <= gap_tolerance:
        return 0.0, nearest_distance
    return gap, nearest_distance


def radial_subspace_diagnostics(
    eigenvectors: NDArray[np.complex128],
    eigenvalues: NDArray[np.float64],
    cluster: MackayIcosahedron,
    fermi_energy: float,
    *,
    target_state_count: int = 4,
    degeneracy_tolerance: float = 1.0e-9,
) -> dict[str, Any]:
    """Measure radial localization of the complete near-Fermi spectral subspace.

    The selected subspace contains at least ``target_state_count`` states nearest
    the Fermi level.  Any additional exactly/near-degenerate states at the cutoff
    are included.  Shell weights are computed from the subspace projector, making
    the result invariant under arbitrary basis rotations inside a degenerate block.

    Radial PR = 1 / sum_s w_s^2, where w_s is the normalized probability weight
    on shell s.  Surface enrichment = outer-shell weight divided by the fraction
    of all atoms belonging to the outer shell.  Values above one indicate surface
    enhancement relative to a uniform per-site probability distribution.
    """
    if isinstance(target_state_count, bool) or not isinstance(target_state_count, (int, np.integer)):
        raise TypeError("target_state_count must be an integer")
    if target_state_count < 1:
        raise ValueError("target_state_count must be a positive integer")
    if not math.isfinite(degeneracy_tolerance) or degeneracy_tolerance < 0.0:
        raise ValueError("degeneracy_tolerance must be finite and non-negative")

    # Distance to the Fermi level selects the near-gap spectral states.
    distances = np.abs(eigenvalues - float(fermi_energy))
    ordered_distances = np.sort(distances)
    cutoff = float(ordered_distances[min(target_state_count, distances.size) - 1])
    selected = np.flatnonzero(distances <= cutoff + degeneracy_tolerance)
    if selected.size == 0:
        raise AssertionError("near-Fermi subspace selection returned no eigenstates")

    # The diagonal of the selected spectral projector gives a basis-independent site probability.
    selected_vectors = eigenvectors[:, selected]
    site_probability_sum = np.sum(np.abs(selected_vectors) ** 2, axis=1, dtype=_FLOAT)
    site_probability = site_probability_sum / float(selected.size)

    # Summing site probabilities by radial shell yields a normalized radial distribution.
    shell_weights = np.asarray([
        np.sum(site_probability[cluster.shell_index == shell], dtype=_FLOAT)
        for shell in range(cluster.order + 1)
    ], dtype=_FLOAT)
    shell_weight_sum = float(np.sum(shell_weights, dtype=_FLOAT))
    if not math.isfinite(shell_weight_sum) or shell_weight_sum <= 0.0:
        raise FloatingPointError("near-Fermi radial probability is invalid")
    shell_weights /= shell_weight_sum

    # The radial participation ratio counts the effective number of occupied shells.
    radial_participation_ratio = float(1.0 / np.sum(shell_weights**2, dtype=_FLOAT))
    surface_weight = float(shell_weights[-1])
    surface_site_fraction = float(cluster.surface_indices.size / cluster.n_sites)
    surface_enrichment = surface_weight / surface_site_fraction

    # A uniform probability per atom is the nonlocalized reference distribution for this cluster geometry.
    uniform_shell_weights = np.asarray(cluster.shell_counts, dtype=_FLOAT) / float(cluster.n_sites)
    uniform_radial_pr = float(1.0 / np.sum(uniform_shell_weights**2, dtype=_FLOAT))

    if not bool(np.all(np.isfinite(shell_weights))):
        raise FloatingPointError("radial shell weights contain NaN or infinity")
    if abs(float(np.sum(shell_weights)) - 1.0) > 1.0e-12:
        raise AssertionError("radial shell weights failed normalization")

    return {
        "selected_state_count": int(selected.size),
        "selection_cutoff_eV": cutoff,
        "selected_eigenvalues_eV": [float(eigenvalues[index]) for index in selected],
        "shell_weights": [float(value) for value in shell_weights],
        "radial_participation_ratio": radial_participation_ratio,
        "uniform_site_radial_pr": uniform_radial_pr,
        "surface_weight": surface_weight,
        "surface_site_fraction": surface_site_fraction,
        "surface_enrichment": float(surface_enrichment),
        "interpretation": (
            "surface-enhanced" if surface_enrichment > 1.0 + 1.0e-8
            else "not surface-enhanced relative to uniform per-site weight"
        ),
    }


def run_single_sweep_point(
    cluster: MackayIcosahedron,
    flux_density: float,
    *,
    hopping: float,
    fermi_energy: float,
    onsite_energy: float,
    target_state_count: int,
    gap_tolerance: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Diagonalize one cluster/field pair and audit its radial near-gap subspace."""
    field_value = _finite_scalar(flux_density, "flux_density")
    # The Peierls phase is the only time-reversal-breaking term in this Stage 6 model.
    hamiltonian = build_peierls_hamiltonian(
        cluster,
        hopping=hopping,
        flux_density=field_value,
        onsite_energy=onsite_energy,
    )

    # Dense Hermitian diagonalization is exact for these small N=13,55,147 acceptance clusters.
    eigenvalues, eigenvectors = linalg.eigh(hamiltonian.toarray(), check_finite=True, driver="evd")
    if not bool(np.all(np.isfinite(eigenvalues))) or not bool(np.all(np.isfinite(eigenvectors))):
        raise FloatingPointError("cluster eigensystem contains NaN or infinity")

    # The fixed Fermi energy is held constant across every size and field point.
    spectral_gap, nearest_fermi_distance = _fermi_gap(
        eigenvalues, fermi_energy, gap_tolerance=gap_tolerance
    )
    radial = radial_subspace_diagnostics(
        np.asarray(eigenvectors, dtype=np.complex128),
        np.asarray(eigenvalues, dtype=_FLOAT),
        cluster,
        fermi_energy,
        target_state_count=target_state_count,
    )

    # A second Hamiltonian at the opposite field checks the exact spinless TR relation.
    opposite_hamiltonian = build_peierls_hamiltonian(
        cluster,
        hopping=hopping,
        flux_density=-field_value,
        onsite_energy=onsite_energy,
    )
    covariance_residual = time_reversal_conjugation_residual(hamiltonian, opposite_hamiltonian)
    breaking_residual = time_reversal_breaking_residual(hamiltonian)

    # The finite cluster's 3D geometry makes each current 2D topology diagnostic inapplicable.
    record = {
        "order": cluster.order,
        "N": cluster.n_sites,
        "flux_density_rad_per_lattice_area": field_value,
        "hopping_eV": float(hopping),
        "onsite_energy_eV": float(onsite_energy),
        "fermi_energy_eV": float(fermi_energy),
        "spectral_gap_eV": spectral_gap,
        "nearest_fermi_distance_eV": nearest_fermi_distance,
        "local_chern_marker": _TOPOLOGY_UNDEFINED,
        "localizer_index": _TOPOLOGY_UNDEFINED,
        "localizer_gap_eV": _TOPOLOGY_UNDEFINED,
        "topology_status": "UNDEFINED_3D_GEOMETRY",
        "topology_reason": _TOPOLOGY_REASON,
        "time_reversal_covariance_residual": covariance_residual,
        "time_reversal_breaking_residual": breaking_residual,
        **radial,
    }

    # Per-state entries preserve the selected eigenvalues while the aggregate remains degeneracy invariant.
    state_records: list[dict[str, Any]] = []
    selected_indices = np.flatnonzero(
        np.abs(eigenvalues - fermi_energy)
        <= radial["selection_cutoff_eV"] + 1.0e-9
    )
    for local_number, eigen_index in enumerate(selected_indices):
        # Each selected eigenvector is normalized by Hermitian diagonalization.
        probabilities = np.abs(eigenvectors[:, eigen_index]) ** 2
        shell_weights = [
            float(np.sum(probabilities[cluster.shell_index == shell], dtype=_FLOAT))
            for shell in range(cluster.order + 1)
        ]
        # The state-level radial PR is provided as a descriptive value; subspace PR is the robust primary metric.
        state_pr = float(1.0 / np.sum(np.asarray(shell_weights, dtype=_FLOAT) ** 2))
        state_records.append({
            "order": cluster.order,
            "N": cluster.n_sites,
            "flux_density_rad_per_lattice_area": field_value,
            "near_gap_state_number": local_number,
            "eigenvalue_eV": float(eigenvalues[eigen_index]),
            "distance_to_fermi_eV": float(abs(eigenvalues[eigen_index] - fermi_energy)),
            "state_radial_participation_ratio": state_pr,
            "state_surface_weight": float(shell_weights[-1]),
            "shell_weights": json.dumps(shell_weights, separators=(",", ":")),
            "degenerate_subspace_note": (
                "Individual eigenvectors in a degenerate subspace are basis-dependent; "
                "use the aggregate projector-derived metrics in stage6_sweep.csv."
            ),
        })
    return record, state_records


def run_stage6_sweep(
    *,
    orders: Sequence[int] = (1, 2, 3),
    flux_values: Sequence[float] = tuple(np.linspace(-1.0, 1.0, 9)),
    hopping: float = 1.0,
    fermi_energy: float = -0.15,
    onsite_energy: float = 0.0,
    target_state_count: int = 4,
    gap_tolerance: float = 1.0e-10,
) -> dict[str, Any]:
    """Run the predeclared Stage 6 sweep for all requested orders and fields."""
    order_list: list[int] = []
    for value in orders:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError("each cluster order must be an integer")
        order_list.append(int(value))
    order_values = tuple(order_list)
    fields = tuple(_finite_scalar(value, "flux_values entry") for value in flux_values)
    hopping_value = _finite_scalar(hopping, "hopping")
    fermi_value = _finite_scalar(fermi_energy, "fermi_energy")
    onsite_value = _finite_scalar(onsite_energy, "onsite_energy")
    if isinstance(target_state_count, bool) or not isinstance(target_state_count, (int, np.integer)):
        raise TypeError("target_state_count must be an integer")
    if target_state_count < 1:
        raise ValueError("target_state_count must be a positive integer")
    if not order_values or not fields:
        raise ValueError("orders and flux_values must both be non-empty")
    if len(set(order_values)) != len(order_values):
        raise ValueError("orders must not contain duplicates")
    if len(set(fields)) != len(fields):
        raise ValueError("flux_values must not contain duplicates")
    if not math.isfinite(gap_tolerance) or gap_tolerance < 0.0:
        raise ValueError("gap_tolerance must be finite and non-negative")

    records: list[dict[str, Any]] = []
    state_records: list[dict[str, Any]] = []
    cluster_summaries: list[dict[str, Any]] = []
    for order in order_values:
        # Geometry and its closed-form shell count are validated before any Hamiltonian is built.
        cluster = build_mackay_icosahedron(order)
        if cluster.n_sites != mackay_magic_number(order):
            raise AssertionError("Mackay shell count does not match the closed-form formula")
        cluster_summaries.append({
            "order": order,
            "N": cluster.n_sites,
            "closed_form_N": mackay_magic_number(order),
            "shell_counts_center_then_outer": list(cluster.shell_counts),
            "bond_count": int(cluster.edges.shape[0]),
            "connected_components": cluster.connected_component_count,
            "surface_site_count": int(cluster.surface_indices.size),
            "surface_site_fraction": float(cluster.surface_indices.size / cluster.n_sites),
            "minimum_bond_length": float(np.min(cluster.edge_lengths)),
            "maximum_bond_length": float(np.max(cluster.edge_lengths)),
            "geometry_metadata": cluster.metadata,
        })
        for field_value in fields:
            # Each sweep point is recorded, including points with small or absent Fermi gaps.
            record, per_state = run_single_sweep_point(
                cluster,
                field_value,
                hopping=hopping_value,
                fermi_energy=fermi_value,
                onsite_energy=onsite_value,
                target_state_count=target_state_count,
                gap_tolerance=gap_tolerance,
            )
            records.append(record)
            state_records.extend(per_state)

    # Paired positive/negative fields verify the expected spectral equivalence under spinless time reversal.
    record_lookup = {
        (int(record["order"]), round(float(record["flux_density_rad_per_lattice_area"]), 12)): record
        for record in records
    }
    maximum_gap_pair_error = 0.0
    maximum_radial_pair_error = 0.0
    for record in records:
        order = int(record["order"])
        field_value = float(record["flux_density_rad_per_lattice_area"])
        partner = record_lookup.get((order, round(-field_value, 12)))
        if partner is None or field_value < 0.0:
            continue
        if record["spectral_gap_eV"] is not None and partner["spectral_gap_eV"] is not None:
            # Time-reversed spectra have identical occupied/unoccupied energy separations.
            maximum_gap_pair_error = max(
                maximum_gap_pair_error,
                abs(float(record["spectral_gap_eV"]) - float(partner["spectral_gap_eV"])),
            )
        # Complex conjugation preserves all position-diagonal radial probability distributions.
        maximum_radial_pair_error = max(
            maximum_radial_pair_error,
            abs(float(record["radial_participation_ratio"]) - float(partner["radial_participation_ratio"])),
            abs(float(record["surface_weight"]) - float(partner["surface_weight"])),
        )

    # Global summaries are descriptive only and never infer topology from a spectral gap.
    per_order_summary: list[dict[str, Any]] = []
    for order in order_values:
        order_records = [record for record in records if record["order"] == order]
        enrichments = [float(record["surface_enrichment"]) for record in order_records]
        radial_prs = [float(record["radial_participation_ratio"]) for record in order_records]
        gaps = [record["spectral_gap_eV"] for record in order_records if record["spectral_gap_eV"] is not None]
        per_order_summary.append({
            "order": order,
            "N": mackay_magic_number(order),
            "field_points": len(order_records),
            "minimum_spectral_gap_eV": None if not gaps else float(min(gaps)),
            "maximum_spectral_gap_eV": None if not gaps else float(max(gaps)),
            "mean_radial_participation_ratio": float(np.mean(radial_prs)),
            "mean_surface_weight": float(np.mean([
                float(record["surface_weight"]) for record in order_records
            ])),
            "mean_surface_enrichment": float(np.mean(enrichments)),
            "minimum_surface_enrichment": float(min(enrichments)),
            "maximum_surface_enrichment": float(max(enrichments)),
            "fraction_field_points_surface_enhanced": float(
                np.mean(np.asarray(enrichments, dtype=_FLOAT) > 1.0 + 1.0e-8)
            ),
            "consistent_surface_enhancement": bool(
                min(enrichments) > 1.0 + 1.0e-8
            ),
            "topological_invariant": _TOPOLOGY_UNDEFINED,
        })

    return {
        "stage": 6,
        "status": "PARTIAL_BLOCKED_TOPOLOGY_DIMENSION_MISMATCH",
        "scientific_gate_passed": False,
        "units": {
            "hbar": 1,
            "energy": "eV",
            "length": "lattice units",
            "flux_density": "radians per lattice-area unit, q=hbar=1",
        },
        "model": {
            "name": "ideal Mackay icosahedral graph with spinless orbital Peierls flux",
            "hopping_eV": hopping_value,
            "onsite_energy_eV": onsite_value,
            "fermi_energy_eV": fermi_value,
            "target_near_gap_state_count": int(target_state_count),
            "flux_values": [float(value) for value in fields],
            "time_reversal_action": "complex conjugation; B -> -B",
            "topological_term_note": (
                "The Peierls field breaks time reversal but is not the Stage 5 honeycomb Haldane mass. "
                "No topological invariant is inferred from it."
            ),
        },
        "topology_limitation": {
            "status": _TOPOLOGY_UNDEFINED,
            "reason": _TOPOLOGY_REASON,
            "required_next_step": (
                "Define a physically justified weak-Chern stack with periodic 2D slices, "
                "a constrained Hopf/crystalline model with its matching invariant, or a "
                "2D Hamiltonian on the outer curved surface with a surface-appropriate Chern diagnostic."
            ),
        },
        "cluster_summaries": cluster_summaries,
        "per_order_summaries": per_order_summary,
        "time_reversal_sweep_checks": {
            "maximum_hamiltonian_covariance_residual": float(max(
                record["time_reversal_covariance_residual"] for record in records
            )),
            "maximum_paired_spectral_gap_error_eV": float(maximum_gap_pair_error),
            "maximum_paired_radial_metric_error": float(maximum_radial_pair_error),
            "relation_checked": "H(-B) = H(B)*; spectra and radial projector weights are even in B",
        },
        "records": records,
        "near_gap_states": state_records,
        "acceptance": {
            "T14_finite_size_topological_invariant_scaling": "UNDEFINED: no valid 2D invariant for the full 3D Mackay cluster",
            "T15_boundary_localization": (
                "RADIAL_METRICS_RECORDED; no consistent boundary enhancement across the full sweep "
                "is established for the larger clusters"
            ),
        },
        "not_verified_assumptions": [
            "The ideal shell-stack coordinates are not a material-specific relaxed geometry.",
            "The Peierls field is an orbital magnetic perturbation, not the honeycomb Haldane mass.",
            "The 2D Bott, Bianco-Resta, and localizer diagnostics are not applied to 3D coordinates.",
            "Radial localization is measured relative to concentric geometric shells, not a real-material surface potential.",
            "No topological phase is confirmed or excluded by this sweep.",
        ],
    }


def write_stage6_outputs(report: dict[str, Any], output_directory: str | Path) -> None:
    """Write JSON plus aggregate and per-eigenstate raw CSV files."""
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    # The JSON report preserves every sweep record and its explicit UNDEFINED topology status.
    json_path = output_path / "stage6_validation.json"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # The aggregate CSV contains one row per cluster size and magnetic-field value.
    aggregate_rows = report["records"]
    aggregate_fields = [
        "order", "N", "flux_density_rad_per_lattice_area", "hopping_eV",
        "onsite_energy_eV", "fermi_energy_eV", "spectral_gap_eV",
        "nearest_fermi_distance_eV", "local_chern_marker", "localizer_index",
        "localizer_gap_eV", "topology_status", "topology_reason",
        "time_reversal_covariance_residual", "time_reversal_breaking_residual",
        "selected_state_count", "selection_cutoff_eV", "selected_eigenvalues_eV",
        "shell_weights", "radial_participation_ratio", "uniform_site_radial_pr",
        "surface_weight", "surface_site_fraction", "surface_enrichment", "interpretation",
    ]
    with (output_path / "stage6_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=aggregate_fields, extrasaction="ignore")
        writer.writeheader()
        for row in aggregate_rows:
            # Arrays are serialized compactly so each raw field point remains one CSV record.
            serialized = dict(row)
            serialized["selected_eigenvalues_eV"] = json.dumps(row["selected_eigenvalues_eV"])
            serialized["shell_weights"] = json.dumps(row["shell_weights"])
            writer.writerow(serialized)

    # The state CSV preserves each selected eigenvalue and its shell probability distribution.
    state_rows = report["near_gap_states"]
    state_fields = [
        "order", "N", "flux_density_rad_per_lattice_area", "near_gap_state_number",
        "eigenvalue_eV", "distance_to_fermi_eV", "state_radial_participation_ratio",
        "state_surface_weight", "shell_weights", "degenerate_subspace_note",
    ]
    with (output_path / "stage6_near_gap_states.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=state_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(state_rows)


def main() -> int:
    """Run the deterministic Stage 6 acceptance sweep from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=".", help="directory for JSON and CSV outputs")
    parser.add_argument("--orders", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--fields", nargs="+", type=float, default=list(np.linspace(-1.0, 1.0, 9)))
    arguments = parser.parse_args()

    # The complete sweep uses fixed model parameters and does not tune a field to produce a desired signal.
    report = run_stage6_sweep(orders=arguments.orders, flux_values=arguments.fields)
    write_stage6_outputs(report, arguments.output)
    print(json.dumps({
        "status": report["status"],
        "cluster_counts": [item["N"] for item in report["cluster_summaries"]],
        "sweep_rows": len(report["records"]),
        "near_gap_state_rows": len(report["near_gap_states"]),
        "topology_status": report["topology_limitation"]["status"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
