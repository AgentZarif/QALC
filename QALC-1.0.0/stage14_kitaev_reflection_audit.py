"""Stage 14: independent 1D class-D reflection/transfer audit.

The finite Kitaev chain's two-terminal reflection parity is compared across
chain lengths against the existing quasi-1D transfer-matrix Lyapunov spectrum.
Disorder profiles are prefix-matched: each finite chain receives the first N
slices of the exact profile used by the transfer calculation.

This is a validation study, not a phase-diagram or universality claim.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from qalc_scattering import kitaev_chain_reflection_diagnostic
from qalc_transfer_matrix import chiral_pwave_transfer_matrix_lyapunov


def run_stage14(
    output_dir: str | Path = "data/stage14",
    *,
    lengths=(24, 48, 80),
    chemical_potentials=(-3.0, -2.0, -1.0),
    disorder_amplitudes=(0.0, 0.5, 1.5, 3.0),
    seeds=(11, 23, 37),
    hopping=1.0,
    pairing=0.5,
    coupling=0.8,
    transfer_iterations=4000,
    transfer_burn_in=500,
):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lengths = tuple(int(x) for x in lengths)
    mus = tuple(float(x) for x in chemical_potentials)
    disorders = tuple(float(x) for x in disorder_amplitudes)
    seeds = tuple(int(x) for x in seeds)
    if not lengths or min(lengths) < 2 or len(set(lengths)) != len(lengths):
        raise ValueError("lengths must be unique integers >= 2")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if any(w < 0 for w in disorders):
        raise ValueError("disorder amplitudes must be non-negative")

    records = []
    transfer_records = []
    profile_length = int(transfer_iterations) + int(transfer_burn_in)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        unit_profile = rng.uniform(-1.0, 1.0, size=(profile_length, 1))
        for mu in mus:
            for disorder in disorders:
                profile = disorder * unit_profile
                # The transfer matrix and every finite chain share this exact
                # disorder sequence through prefix matching.
                transfer = chiral_pwave_transfer_matrix_lyapunov(
                    1, hopping=hopping, chemical_potential=mu, pairing=pairing,
                    disorder_amplitude=disorder, seed=seed,
                    iterations=int(transfer_iterations), burn_in=int(transfer_burn_in),
                    disorder_profile=profile,
                )
                exponents = transfer["lyapunov_exponents_ascending"]
                min_abs = float(min(abs(x) for x in exponents))
                transfer_records.append({
                    "chemical_potential": mu,
                    "disorder_amplitude": disorder,
                    "seed": seed,
                    "smallest_positive_lyapunov_exponent": transfer["smallest_positive_lyapunov_exponent"],
                    "quasi_1d_localization_length": transfer["quasi_1d_localization_length"],
                    "minimum_absolute_lyapunov_exponent": min_abs,
                    "zero_energy_exponent_pairing_residual": transfer["zero_energy_exponent_pairing_residual"],
                    "lyapunov_exponents_ascending": exponents,
                })
                for length in lengths:
                    if length > profile_length:
                        raise ValueError("largest chain length exceeds generated disorder profile")
                    diag = kitaev_chain_reflection_diagnostic(
                        length, hopping=hopping, chemical_potential=mu, pairing=pairing,
                        disorder_amplitude=disorder, disorder_seed=seed,
                        disorder_profile=profile[:length, 0], coupling=coupling,
                    )
                    records.append({
                        "n_sites": length,
                        "chemical_potential": mu,
                        "disorder_amplitude": disorder,
                        "seed": seed,
                        "reflection_parity": diag["reflection_parity"],
                        "classification": diag["classification"],
                        "majorana_reflection_determinant": diag["majorana_reflection_determinant"],
                        "reflection_unitarity_residual": diag["reflection_unitarity_residual"],
                        "reflection_particle_hole_residual": diag["reflection_particle_hole_residual"],
                        "scattering_unitarity_residual": diag["scattering_unitarity_residual"],
                        "left_to_right_transmission_probability_frobenius": diag["left_to_right_transmission_probability_frobenius"],
                        "transfer_minimum_absolute_lyapunov_exponent": min_abs,
                        "transfer_smallest_positive_lyapunov_exponent": transfer["smallest_positive_lyapunov_exponent"],
                        "clean_analytic_topological_criterion": diag["clean_analytic_topological_criterion"],
                    })

    csv_path = out / "stage14_kitaev_reflection_ensemble.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    transfer_csv_path = out / "stage14_transfer_lyapunov.csv"
    with transfer_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(transfer_records[0].keys()))
        writer.writeheader()
        writer.writerows(transfer_records)

    groups = defaultdict(list)
    for row in records:
        groups[(row["chemical_potential"], row["disorder_amplitude"], row["seed"])].append(row)
    stability = []
    for (mu, disorder, seed), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda x: x["n_sites"])
        parities = [row["reflection_parity"] for row in rows]
        all_defined = all(p in (-1, 1) for p in parities)
        stable = bool(all_defined and len(set(parities)) == 1)
        stability.append({
            "chemical_potential": mu,
            "disorder_amplitude": disorder,
            "seed": seed,
            "parities_by_length": {str(row["n_sites"]): row["reflection_parity"] for row in rows},
            "all_lengths_defined": all_defined,
            "parity_stable_across_lengths": stable,
        })

    clean_agreements = []
    for row in records:
        if row["disorder_amplitude"] == 0.0 and row["clean_analytic_topological_criterion"] is not None:
            expected = -1 if row["clean_analytic_topological_criterion"] else 1
            clean_agreements.append(row["reflection_parity"] == expected)

    summary = {
        "stage": 14,
        "study": "1D Kitaev-chain reflection parity versus quasi-1D transfer-matrix localization",
        "parameters": {
            "lengths": list(lengths),
            "chemical_potentials": list(mus),
            "disorder_amplitudes": list(disorders),
            "seeds": list(seeds),
            "hopping": float(hopping),
            "pairing": {"real": float(complex(pairing).real), "imag": float(complex(pairing).imag)},
            "lead_coupling": float(coupling),
            "transfer_iterations": int(transfer_iterations),
            "transfer_burn_in": int(transfer_burn_in),
            "profile_matching": "Each finite chain uses the first N sites of the same generated profile passed to the transfer-matrix solver.",
        },
        "counts": {
            "finite_chain_samples": len(records),
            "transfer_matrix_samples": len(transfer_records),
            "reflection_parity_defined": sum(row["reflection_parity"] in (-1, 1) for row in records),
            "reflection_parity_undefined": sum(row["reflection_parity"] is None for row in records),
            "all_length_groups": len(stability),
            "groups_stable_across_all_lengths": sum(item["parity_stable_across_lengths"] for item in stability),
            "clean_analytic_comparisons": len(clean_agreements),
            "clean_analytic_parity_agreements": sum(clean_agreements),
        },
        "residual_maxima": {
            "scattering_unitarity": max(row["scattering_unitarity_residual"] for row in records),
            "reflection_unitarity": max(row["reflection_unitarity_residual"] for row in records),
            "reflection_particle_hole": max(row["reflection_particle_hole_residual"] for row in records),
            "transfer_zero_energy_exponent_pairing": max(
                row["zero_energy_exponent_pairing_residual"] for row in transfer_records
                if row["zero_energy_exponent_pairing_residual"] is not None
            ),
        },
        "length_stability": stability,
        "transfer_matrix_summary": transfer_records,
        "interpretation": (
            "This audit tests a 1D class-D scattering invariant in a model with a known clean criterion. "
            "In the clean gapped samples, determinant signs are checked against |mu|<2|t|. "
            "For disorder, finite-length reflection parity is retained only when reflection is unitary; "
            "parity stability across lengths is reported rather than assumed. The positive Lyapunov exponent "
            "provides a localization scale, while the full exponent set is preserved to expose near-zero modes. "
            "Neither finite-size stability nor a positive localization exponent alone proves a thermodynamic phase."
        ),
        "scope_warning": (
            "One-dimensional spinless Kitaev chain only. The result does not establish a 2D bulk-boundary "
            "correspondence, a disorder critical exponent, or a new topological phase."
        ),
    }
    json_path = out / "stage14_kitaev_reflection_audit.json"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return {"summary": summary, "csv": str(csv_path), "transfer_csv": str(transfer_csv_path), "json": str(json_path)}


if __name__ == "__main__":
    result = run_stage14()
    print(json.dumps({"counts": result["summary"]["counts"],
                      "residual_maxima": result["summary"]["residual_maxima"],
                      "artifacts": {"csv": result["csv"], "transfer_csv": result["transfer_csv"],
                                    "json": result["json"]}}, indent=2))
