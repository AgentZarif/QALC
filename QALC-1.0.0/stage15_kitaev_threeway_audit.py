"""Stage 15: independent 1D class-D invariant cross-validation.

Compares the open-chain reflection parity, the periodic/antiperiodic
real-space Majorana Pfaffian parity switch, and a signed zero-energy Majorana
recurrence Lyapunov index on exactly matched onsite-disorder prefixes.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from qalc_bdg import kitaev_is_topological
from qalc_kitaev_invariants import (
    kitaev_majorana_transfer_lyapunov,
    kitaev_ring_pfaffian_parity_switch,
)
from qalc_scattering import kitaev_chain_reflection_diagnostic


def run_stage15(
    output_dir: str | Path = "data/stage15",
    *,
    lengths=(32, 48, 64),
    chemical_potentials=(-3.0, -1.0),
    disorder_amplitudes=(0.0, 0.5, 2.0, 3.5),
    seeds=(11, 23, 37),
    hopping=1.0,
    pairing=0.5,
    lead_coupling=0.8,
    transfer_zero_tolerance=0.03,
    pfaffian_tolerance=1.0e-11,
):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lengths = tuple(int(x) for x in lengths)
    mus = tuple(float(x) for x in chemical_potentials)
    disorders = tuple(float(x) for x in disorder_amplitudes)
    seeds = tuple(int(x) for x in seeds)
    if not lengths or min(lengths) < 8 or len(set(lengths)) != len(lengths):
        raise ValueError("lengths must be unique integers >= 8")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if any(w < 0.0 for w in disorders):
        raise ValueError("disorder amplitudes must be non-negative")
    if not all(np.isfinite(x) for x in mus):
        raise ValueError("chemical potentials must be finite")

    rows = []
    for seed in seeds:
        for disorder in disorders:
            rng = np.random.default_rng(seed)
            full_profile = (rng.uniform(-disorder, disorder, size=max(lengths))
                            if disorder > 0.0 else np.zeros(max(lengths)))
            for mu in mus:
                for length in lengths:
                    profile = full_profile[:length].copy()
                    reflect = kitaev_chain_reflection_diagnostic(
                        length, hopping=hopping, chemical_potential=mu,
                        pairing=pairing, disorder_amplitude=disorder,
                        disorder_seed=seed, disorder_profile=profile,
                        coupling=lead_coupling,
                    )
                    pfaffian = kitaev_ring_pfaffian_parity_switch(
                        length, hopping=hopping, chemical_potential=mu,
                        pairing=pairing, disorder_amplitude=disorder,
                        disorder_seed=seed, disorder_profile=profile,
                        tolerance=pfaffian_tolerance,
                    )
                    transfer = kitaev_majorana_transfer_lyapunov(
                        hopping=hopping, chemical_potential=mu, pairing=pairing,
                        disorder_amplitude=disorder, seed=seed,
                        iterations=length, disorder_profile=profile,
                        zero_tolerance=transfer_zero_tolerance,
                    )
                    r_index = reflect["reflection_parity"]
                    p_index = pfaffian["periodic_antiperiodic_pfaffian_parity_switch"]
                    t_index = transfer["majorana_transfer_index"]
                    all_defined = all(x in (-1, 1) for x in (r_index, p_index, t_index))
                    rows.append({
                        "n_sites": length,
                        "chemical_potential": mu,
                        "disorder_amplitude": disorder,
                        "seed": seed,
                        "reflection_index": r_index,
                        "pfaffian_parity_switch_index": p_index,
                        "majorana_transfer_index": t_index,
                        "all_three_defined": all_defined,
                        "all_three_agree": bool(all_defined and r_index == p_index == t_index),
                        "reflection_unitarity_residual": reflect["reflection_unitarity_residual"],
                        "reflection_particle_hole_residual": reflect["reflection_particle_hole_residual"],
                        "full_scattering_unitarity_residual": reflect["scattering_unitarity_residual"],
                        "transmission_probability_frobenius": reflect["left_to_right_transmission_probability_frobenius"],
                        "periodic_pfaffian_sign": pfaffian["boundary_records"][0]["pfaffian_sign"],
                        "antiperiodic_pfaffian_sign": pfaffian["boundary_records"][1]["pfaffian_sign"],
                        "pfaffian_hermiticity_residual_max": max(x["hermiticity_residual"] for x in pfaffian["boundary_records"]),
                        "pfaffian_particle_hole_residual_max": max(x["particle_hole_residual"] for x in pfaffian["boundary_records"]),
                        "pfaffian_majorana_skew_residual_max": max(x["majorana_skew_residual"] for x in pfaffian["boundary_records"]),
                        "largest_majorana_lyapunov_exponent": transfer["largest_lyapunov_exponent"],
                        "smallest_majorana_lyapunov_exponent": transfer["smallest_lyapunov_exponent"],
                        "majorana_exponent_sum_residual": transfer["exponent_sum_residual"],
                        "clean_analytic_index": (
                            -1 if kitaev_is_topological(hopping=hopping, chemical_potential=mu, pairing=pairing)
                            else 1
                        ) if disorder == 0.0 and abs(abs(mu) - 2.0 * abs(hopping)) > 1.0e-12 else None,
                    })

    csv_path = out / "stage15_threeway_ensemble.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    groups = defaultdict(list)
    for row in rows:
        groups[(row["chemical_potential"], row["disorder_amplitude"], row["seed"])].append(row)
    convergence = []
    for key, group in sorted(groups.items()):
        group = sorted(group, key=lambda item: item["n_sites"])
        summary_row = {
            "chemical_potential": key[0],
            "disorder_amplitude": key[1],
            "seed": key[2],
        }
        for field in ("reflection_index", "pfaffian_parity_switch_index", "majorana_transfer_index"):
            vals = [r[field] for r in group]
            summary_row[field + "_by_length"] = {str(r["n_sites"]): r[field] for r in group}
            summary_row[field + "_stable_when_defined"] = bool(
                all(v in (-1, 1) for v in vals) and len(set(vals)) == 1
            )
        summary_row["all_three_agree_at_every_length"] = bool(
            all(r["all_three_agree"] for r in group)
        )
        convergence.append(summary_row)

    clean_rows = [r for r in rows if r["clean_analytic_index"] in (-1, 1)]
    clean_checks = {
        "samples": len(clean_rows),
        "reflection_matches_analytic": sum(r["reflection_index"] == r["clean_analytic_index"] for r in clean_rows),
        "pfaffian_matches_analytic": sum(r["pfaffian_parity_switch_index"] == r["clean_analytic_index"] for r in clean_rows),
        "transfer_matches_analytic": sum(r["majorana_transfer_index"] == r["clean_analytic_index"] for r in clean_rows),
    }
    defined_rows = [r for r in rows if r["all_three_defined"]]
    pairwise = {}
    for left, right in (("reflection_index", "pfaffian_parity_switch_index"),
                        ("reflection_index", "majorana_transfer_index"),
                        ("pfaffian_parity_switch_index", "majorana_transfer_index")):
        compared = [r for r in rows if r[left] in (-1, 1) and r[right] in (-1, 1)]
        pairwise[f"{left}__vs__{right}"] = {
            "defined_comparisons": len(compared),
            "agreements": sum(r[left] == r[right] for r in compared),
        }
    summary = {
        "stage": 15,
        "study": "1D Kitaev chain: reflection versus real-space PBC/APBC Pfaffian switch versus signed Majorana transfer exponent",
        "parameters": {
            "lengths": list(lengths),
            "chemical_potentials": list(mus),
            "disorder_amplitudes": list(disorders),
            "seeds": list(seeds),
            "hopping": float(hopping),
            "pairing": {"real": float(complex(pairing).real), "imag": float(complex(pairing).imag)},
            "lead_coupling": float(lead_coupling),
            "transfer_zero_tolerance": float(transfer_zero_tolerance),
            "pfaffian_tolerance": float(pfaffian_tolerance),
            "profile_matching": "For each seed and disorder amplitude, all three diagnostics use the identical prefix of one generated onsite-disorder sequence.",
        },
        "counts": {
            "samples": len(rows),
            "all_three_defined": len(defined_rows),
            "all_three_agree": sum(r["all_three_agree"] for r in rows),
            "three_way_agreement_rate_when_all_defined": (
                sum(r["all_three_agree"] for r in defined_rows) / len(defined_rows) if defined_rows else None
            ),
            "reflection_defined": sum(r["reflection_index"] in (-1, 1) for r in rows),
            "pfaffian_defined": sum(r["pfaffian_parity_switch_index"] in (-1, 1) for r in rows),
            "transfer_defined": sum(r["majorana_transfer_index"] in (-1, 1) for r in rows),
            "three_way_convergence_groups": len(convergence),
            "groups_agree_at_every_length": sum(r["all_three_agree_at_every_length"] for r in convergence),
        },
        "clean_analytic_checks": clean_checks,
        "pairwise_agreement": pairwise,
        "residual_maxima": {
            "full_scattering_unitarity": max(r["full_scattering_unitarity_residual"] for r in rows),
            "reflection_unitarity": max(r["reflection_unitarity_residual"] for r in rows),
            "reflection_particle_hole": max(r["reflection_particle_hole_residual"] for r in rows),
            "pfaffian_hermiticity": max(r["pfaffian_hermiticity_residual_max"] for r in rows),
            "pfaffian_particle_hole": max(r["pfaffian_particle_hole_residual_max"] for r in rows),
            "pfaffian_majorana_skew": max(r["pfaffian_majorana_skew_residual_max"] for r in rows),
            "majorana_transfer_exponent_sum": max(r["majorana_exponent_sum_residual"] for r in rows),
        },
        "length_convergence": convergence,
        "interpretation": (
            "This is a finite-size consistency audit on a real, nearest-neighbour, spinless Kitaev chain. "
            "Reflection uses an open two-lead sample; the Pfaffian method compares a periodic ring with an "
            "antiperiodic ring; the signed transfer method uses the zero-energy Majorana recurrence. "
            "Their agreement on a matched sample is stronger cross-validation than comparing multiple outputs "
            "from one solver, but finite-length agreement does not establish a thermodynamic disorder phase diagram."
        ),
        "scope_warning": (
            "Real pairing, one-dimensional spinless class D, onsite scalar disorder, and finite lengths only. "
            "The Pfaffian parity switch and signed recurrence are not generic invariants for arbitrary BdG models, "
            "and no 2D bulk-boundary correspondence is claimed."
        ),
    }
    json_path = out / "stage15_threeway_audit.json"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return {"summary": summary, "csv": str(csv_path), "json": str(json_path)}


if __name__ == "__main__":
    result = run_stage15()
    print(json.dumps({"counts": result["summary"]["counts"],
                      "clean_analytic_checks": result["summary"]["clean_analytic_checks"],
                      "pairwise_agreement": result["summary"]["pairwise_agreement"],
                      "residual_maxima": result["summary"]["residual_maxima"],
                      "artifacts": {"csv": result["csv"], "json": result["json"]}}, indent=2))
