"""Stage 16: bootstrap finite-size scaling for a disordered Kitaev chain.

The signed Majorana recurrence is evaluated on nested prefixes of independent
onsite-disorder sequences.  Seed-level bootstrap intervals are used for the
ensemble Lyapunov exponent and its positive-chemical-potential zero crossing.
A smaller matched ensemble checks the crossing region against the independent
PBC/APBC Pfaffian and open-chain reflection diagnostics.

This is a finite-size numerical study, not a proof of an infinite-system phase
boundary.  Disorder is iid uniform on [-W, W], pairing is real, and the model
is the nearest-neighbour spinless Kitaev chain.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qalc_kitaev_invariants import (
    kitaev_majorana_transfer_lyapunov,
    kitaev_majorana_transfer_lyapunov_grid,
    kitaev_ring_pfaffian_parity_switch,
)
from qalc_scattering import kitaev_chain_reflection_diagnostic


def _validate_grid(values: Iterable[float], name: str, *, minimum: float | None = None) -> tuple[float, ...]:
    result = tuple(float(x) for x in values)
    if not result or not all(math.isfinite(x) for x in result):
        raise ValueError(f"{name} must be a non-empty finite sequence")
    if len(set(result)) != len(result) or tuple(sorted(result)) != result:
        raise ValueError(f"{name} must be strictly increasing and contain no duplicates")
    if minimum is not None and result[0] < minimum:
        raise ValueError(f"{name} values must be >= {minimum}")
    return result


def _crossing(mu_grid: np.ndarray, exponent_curve: np.ndarray) -> tuple[float | None, str]:
    """Return positive-mu zero crossing by local linear interpolation.

    If the exponent is non-negative already at mu=0, no positive-width
    topological interval is resolved. If it remains negative at the grid edge,
    the crossing is right-censored rather than extrapolated.
    """
    y = np.asarray(exponent_curve, dtype=float)
    if y[0] >= 0.0:
        return 0.0, "NO_RESOLVED_TOPOLOGICAL_WINDOW"
    for i in range(len(mu_grid) - 1):
        if y[i] == 0.0:
            return float(mu_grid[i]), "CROSSING_ON_GRID"
        if y[i] < 0.0 <= y[i + 1]:
            if y[i + 1] == y[i]:
                return float(mu_grid[i + 1]), "CROSSING_ON_GRID"
            root = mu_grid[i] - y[i] * (mu_grid[i + 1] - mu_grid[i]) / (y[i + 1] - y[i])
            return float(root), "INTERPOLATED_ZERO_CROSSING"
    if y[-1] == 0.0:
        return float(mu_grid[-1]), "CROSSING_ON_GRID"
    return None, "CROSSING_ABOVE_MU_GRID"


def _bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator,
                       bootstrap_samples: int) -> tuple[float, float, float, float]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("at least two independent seeds are required for bootstrap intervals")
    idx = rng.integers(0, len(values), size=(bootstrap_samples, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(values.std(ddof=1)), float(lo), float(hi)


def run_stage16(
    output_dir: str | Path = "data/stage16",
    *,
    lengths=(128, 256, 512, 1024),
    chemical_potentials=tuple(np.arange(0.0, 4.0001, 0.25)),
    disorder_amplitudes=(0.0, 1.0, 2.0, 2.5, 3.0, 3.25, 3.5, 3.75, 4.0),
    seeds=(11, 23, 37, 47, 59, 61, 73, 83),
    hopping=1.0,
    pairing=0.5,
    bootstrap_samples=2000,
    bootstrap_seed=20261130,
    zero_tolerance=0.03,
    include_crossvalidation=True,
    crossvalidation_disorders=(0.0, 1.0, 2.5, 3.5, 4.0),
    crossvalidation_seed_count=6,
    crossvalidation_lengths=(64, 128),
    lead_coupling=0.8,
):
    """Run nested-prefix disorder finite-size scaling and selected cross-checks."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lengths = tuple(int(x) for x in lengths)
    if (not lengths or min(lengths) < 8 or len(set(lengths)) != len(lengths)
            or tuple(sorted(lengths)) != lengths):
        raise ValueError("lengths must be strictly increasing unique integers >= 8")
    mus = _validate_grid(chemical_potentials, "chemical_potentials", minimum=0.0)
    disorders = _validate_grid(disorder_amplitudes, "disorder_amplitudes", minimum=0.0)
    raw_seeds = tuple(seeds)
    if any(isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) for s in raw_seeds):
        raise ValueError("seeds must be integers")
    seeds = tuple(int(s) for s in raw_seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("at least two unique independent seeds are required")
    if isinstance(bootstrap_samples, bool) or int(bootstrap_samples) < 200:
        raise ValueError("bootstrap_samples must be an integer >= 200")
    if include_crossvalidation and (
        isinstance(crossvalidation_seed_count, bool)
        or not 2 <= int(crossvalidation_seed_count) <= len(seeds)
    ):
        raise ValueError("crossvalidation_seed_count must be between 2 and the number of seeds")
    if not math.isfinite(float(zero_tolerance)) or float(zero_tolerance) <= 0:
        raise ValueError("zero_tolerance must be finite and positive")
    hopping, pairing = float(hopping), float(pairing)
    if not math.isfinite(hopping) or hopping == 0 or not math.isfinite(pairing) or pairing == 0:
        raise ValueError("hopping and pairing must be finite and nonzero")

    rng = np.random.default_rng(int(bootstrap_seed))
    max_length = max(lengths)
    # Keep one complete independent profile per (W, seed), then pass exact
    # prefixes to every length and every chemical potential.
    profiles: dict[tuple[float, int], np.ndarray] = {}
    for disorder in disorders:
        for seed in seeds:
            if disorder == 0.0:
                profiles[(disorder, seed)] = np.zeros(max_length, dtype=float)
            else:
                profiles[(disorder, seed)] = np.random.default_rng(seed).uniform(
                    -disorder, disorder, size=max_length
                )

    # transfer_values[(W, L)] has shape (n_seeds, n_mu), preserving paired
    # seed identity across chemical potential and length.
    transfer_values: dict[tuple[float, int], np.ndarray] = {}
    raw_rows = []
    for disorder in disorders:
        for length in lengths:
            matrix = np.empty((len(seeds), len(mus)), dtype=float)
            for si, seed in enumerate(seeds):
                profile = profiles[(disorder, seed)][:length]
                result = kitaev_majorana_transfer_lyapunov_grid(
                    mus, hopping=hopping, pairing=pairing,
                    disorder_amplitude=disorder, seed=seed, iterations=length,
                    disorder_profile=profile, zero_tolerance=zero_tolerance,
                )
                largest_values = result["largest_lyapunov_exponents"]
                smallest_values = result["smallest_lyapunov_exponents"]
                residual_values = result["exponent_sum_residuals"]
                for mi, mu in enumerate(mus):
                    exponent = float(largest_values[mi])
                    matrix[si, mi] = exponent
                    raw_rows.append({
                        "disorder_amplitude": disorder,
                        "n_sites": length,
                        "seed": seed,
                        "chemical_potential": mu,
                        "largest_lyapunov_exponent": exponent,
                        "smallest_lyapunov_exponent": float(smallest_values[mi]),
                        "exponent_sum_residual": float(residual_values[mi]),
                        "sample_class": (
                            "TOPOLOGICAL_CANDIDATE" if exponent < -zero_tolerance else
                            "TRIVIAL_CANDIDATE" if exponent > zero_tolerance else "NEAR_ZERO_UNRESOLVED"
                        ),
                    })
            transfer_values[(disorder, length)] = matrix

    raw_csv = out / "stage16_transfer_ensemble.csv"
    with raw_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_rows = []
    critical_rows = []
    max_sum_residual = max(row["exponent_sum_residual"] for row in raw_rows)
    for disorder in disorders:
        for length in lengths:
            matrix = transfer_values[(disorder, length)]
            means = []
            for mi, mu in enumerate(mus):
                sample = matrix[:, mi]
                mean, sd, lo, hi = _bootstrap_mean_ci(sample, rng, int(bootstrap_samples))
                means.append(mean)
                summary_rows.append({
                    "disorder_amplitude": disorder,
                    "n_sites": length,
                    "chemical_potential": mu,
                    "mean_largest_lyapunov_exponent": mean,
                    "seed_standard_deviation": sd,
                    "bootstrap_95pct_ci_lower": lo,
                    "bootstrap_95pct_ci_upper": hi,
                    "topological_candidate_fraction": float(np.mean(sample < -zero_tolerance)),
                    "trivial_candidate_fraction": float(np.mean(sample > zero_tolerance)),
                    "near_zero_unresolved_fraction": float(np.mean(np.abs(sample) <= zero_tolerance)),
                    "bootstrap_seed_count": len(seeds),
                    "bootstrap_resamples": int(bootstrap_samples),
                })
            mean_curve = np.asarray(means, dtype=float)
            mu_critical, crossing_status = _crossing(np.asarray(mus), mean_curve)

            # Paired-seed bootstrap: use the same resampled seed indices across
            # the entire mu curve, preserving within-seed correlations.
            idx = rng.integers(0, len(seeds), size=(int(bootstrap_samples), len(seeds)))
            boot_curves = matrix[idx, :].mean(axis=1)
            roots = []
            no_window_count = 0
            above_grid_count = 0
            for curve in boot_curves:
                root, status = _crossing(np.asarray(mus), curve)
                if status == "NO_RESOLVED_TOPOLOGICAL_WINDOW":
                    no_window_count += 1
                elif status == "CROSSING_ABOVE_MU_GRID":
                    above_grid_count += 1
                elif root is not None:
                    roots.append(root)
            if roots:
                ci_low, ci_high = np.quantile(np.asarray(roots), [0.025, 0.975])
            else:
                ci_low = ci_high = None
            critical_rows.append({
                "disorder_amplitude": disorder,
                "n_sites": length,
                "positive_mu_critical_estimate": mu_critical,
                "critical_estimate_status": crossing_status,
                "bootstrap_95pct_ci_lower_conditional_on_resolved_crossing": (
                    float(ci_low) if ci_low is not None else None
                ),
                "bootstrap_95pct_ci_upper_conditional_on_resolved_crossing": (
                    float(ci_high) if ci_high is not None else None
                ),
                "bootstrap_fraction_with_resolved_positive_mu_crossing": len(roots) / float(bootstrap_samples),
                "bootstrap_fraction_no_resolved_topological_window": no_window_count / float(bootstrap_samples),
                "bootstrap_fraction_crossing_above_mu_grid": above_grid_count / float(bootstrap_samples),
                "seed_count": len(seeds),
                "bootstrap_resamples": int(bootstrap_samples),
            })

    summary_csv = out / "stage16_lyapunov_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    critical_csv = out / "stage16_critical_mu_scaling.csv"
    with critical_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(critical_rows[0]))
        writer.writeheader()
        writer.writerows(critical_rows)

    cross_rows = []
    if include_crossvalidation:
        selected_disorders = _validate_grid(crossvalidation_disorders, "crossvalidation_disorders", minimum=0.0)
        if any(w not in disorders for w in selected_disorders):
            raise ValueError("crossvalidation_disorders must be included in disorder_amplitudes")
        cv_lengths = tuple(int(x) for x in crossvalidation_lengths)
        if not cv_lengths or any(length < 8 or length > max_length for length in cv_lengths):
            raise ValueError("crossvalidation_lengths must be within [8, max(lengths)]")
        cv_lengths = tuple(sorted(set(cv_lengths)))
        cv_seeds = seeds[:int(crossvalidation_seed_count)]
        # Choose one parameter just inside and one just outside the ensemble
        # crossing at the largest available length. If no positive-width phase
        # is resolved, probe mu=0 and the next grid point instead.
        largest_length = max(lengths)
        for disorder in selected_disorders:
            crow = next(r for r in critical_rows if r["disorder_amplitude"] == disorder and r["n_sites"] == largest_length)
            mu_c = crow["positive_mu_critical_estimate"]
            if mu_c is not None and mu_c > 0:
                mu_inside = max(0.0, mu_c - 0.25)
                mu_outside = mu_c + 0.25
            else:
                mu_inside = 0.0
                mu_outside = min(mus[-1], mus[1])
            for mu, side in ((mu_inside, "inside_or_central"), (mu_outside, "outside_or_edge")):
                for seed in cv_seeds:
                    full_profile = profiles[(disorder, seed)]
                    for length in cv_lengths:
                        profile = full_profile[:length]
                        reflection = kitaev_chain_reflection_diagnostic(
                            length, hopping=hopping, chemical_potential=mu,
                            pairing=pairing, disorder_amplitude=disorder,
                            disorder_seed=seed, disorder_profile=profile,
                            coupling=lead_coupling,
                        )
                        pfaffian = kitaev_ring_pfaffian_parity_switch(
                            length, hopping=hopping, chemical_potential=mu,
                            pairing=pairing, disorder_amplitude=disorder,
                            disorder_seed=seed, disorder_profile=profile,
                        )
                        transfer = kitaev_majorana_transfer_lyapunov(
                            hopping=hopping, chemical_potential=mu, pairing=pairing,
                            disorder_amplitude=disorder, seed=seed,
                            iterations=length, disorder_profile=profile,
                            zero_tolerance=zero_tolerance,
                        )
                        r = reflection["reflection_parity"]
                        p = pfaffian["periodic_antiperiodic_pfaffian_parity_switch"]
                        t_index = transfer["majorana_transfer_index"]
                        defined = all(x in (-1, 1) for x in (r, p, t_index))
                        cross_rows.append({
                            "disorder_amplitude": disorder,
                            "n_sites": length,
                            "seed": seed,
                            "chemical_potential": mu,
                            "probe_side": side,
                            "reflection_index": r,
                            "pfaffian_switch_index": p,
                            "majorana_transfer_index": t_index,
                            "all_three_defined": defined,
                            "all_three_agree": bool(defined and r == p == t_index),
                            "reflection_unitarity_residual": reflection["reflection_unitarity_residual"],
                            "transmission_probability_frobenius": reflection["left_to_right_transmission_probability_frobenius"],
                            "pfaffian_periodic_sign": pfaffian["boundary_records"][0]["pfaffian_sign"],
                            "pfaffian_antiperiodic_sign": pfaffian["boundary_records"][1]["pfaffian_sign"],
                            "largest_majorana_lyapunov_exponent": transfer["largest_lyapunov_exponent"],
                        })
        cross_csv = out / "stage16_threeway_spot_checks.csv"
        with cross_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(cross_rows[0]))
            writer.writeheader()
            writer.writerows(cross_rows)
    else:
        cross_csv = None

    critical_drift = {}
    for disorder in disorders:
        group = [r for r in critical_rows if r["disorder_amplitude"] == disorder]
        group.sort(key=lambda r: r["n_sites"])
        critical_drift[str(disorder)] = [
            {
                "n_sites": row["n_sites"],
                "positive_mu_critical_estimate": row["positive_mu_critical_estimate"],
                "critical_estimate_status": row["critical_estimate_status"],
                "bootstrap_fraction_with_resolved_positive_mu_crossing": row["bootstrap_fraction_with_resolved_positive_mu_crossing"],
                "bootstrap_fraction_no_resolved_topological_window": row["bootstrap_fraction_no_resolved_topological_window"],
                "bootstrap_fraction_crossing_above_mu_grid": row["bootstrap_fraction_crossing_above_mu_grid"],
            }
            for row in group
        ]

    # Plot finite-size positive-mu edge estimates. Error bars are conditional
    # on bootstrap resamples with an actually resolved positive crossing; the
    # no-window outcomes are shown separately at zero without a fabricated CI.
    figure_path = out / "stage16_critical_mu_vs_disorder.png"
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for length in lengths:
        group = [r for r in critical_rows if r["n_sites"] == length]
        xs, ys, yerr = [], [], [[], []]
        no_window_x = []
        for row in group:
            xs.append(row["disorder_amplitude"])
            ys.append(row["positive_mu_critical_estimate"])
            lo = row["bootstrap_95pct_ci_lower_conditional_on_resolved_crossing"]
            hi = row["bootstrap_95pct_ci_upper_conditional_on_resolved_crossing"]
            if row["critical_estimate_status"] == "NO_RESOLVED_TOPOLOGICAL_WINDOW":
                no_window_x.append(row["disorder_amplitude"])
                yerr[0].append(0.0)
                yerr[1].append(0.0)
            elif lo is not None and hi is not None:
                yerr[0].append(max(0.0, row["positive_mu_critical_estimate"] - lo))
                yerr[1].append(max(0.0, hi - row["positive_mu_critical_estimate"]))
            else:
                yerr[0].append(0.0)
                yerr[1].append(0.0)
        ax.errorbar(xs, ys, yerr=np.asarray(yerr), marker="o", capsize=3,
                    linewidth=1.2, label=f"L={length}")
        if no_window_x:
            ax.scatter(no_window_x, [0.0] * len(no_window_x), marker="x", s=55)
    ax.set_xlabel("Onsite disorder amplitude W")
    ax.set_ylabel("Positive-μ edge estimate")
    ax.set_title("Finite-size Kitaev-chain disorder scaling")
    ax.set_ylim(bottom=-0.08)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    if cross_rows:
        cv_defined = [r for r in cross_rows if r["all_three_defined"]]
        cv_summary = {
            "samples": len(cross_rows),
            "all_three_defined": len(cv_defined),
            "all_three_agree_when_defined": sum(r["all_three_agree"] for r in cv_defined),
            "three_way_agreement_fraction_when_defined": (
                sum(r["all_three_agree"] for r in cv_defined) / len(cv_defined) if cv_defined else None
            ),
            "reflection_defined": sum(r["reflection_index"] in (-1, 1) for r in cross_rows),
            "pfaffian_defined": sum(r["pfaffian_switch_index"] in (-1, 1) for r in cross_rows),
            "transfer_defined": sum(r["majorana_transfer_index"] in (-1, 1) for r in cross_rows),
        }
    else:
        cv_summary = {"samples": 0, "all_three_defined": 0, "all_three_agree_when_defined": 0,
                      "three_way_agreement_fraction_when_defined": None}

    payload = {
        "stage": 16,
        "study": "Bootstrap finite-size scaling of the signed Majorana Lyapunov exponent in a disordered 1D Kitaev chain",
        "model": {
            "hopping": hopping,
            "pairing": pairing,
            "onsite_disorder": "iid uniform on [-W, W]",
            "positive_mu_crossing_convention": "interpolate the first zero of the ensemble-mean largest exponent for mu >= 0",
        },
        "parameters": {
            "lengths": list(lengths),
            "chemical_potentials": list(mus),
            "disorder_amplitudes": list(disorders),
            "seeds": list(seeds),
            "bootstrap_samples": int(bootstrap_samples),
            "bootstrap_seed": int(bootstrap_seed),
            "zero_tolerance_for_sample_labels": float(zero_tolerance),
            "nested_profile_prefixes": True,
            "crossvalidation_enabled": bool(include_crossvalidation),
            "crossvalidation_lengths": list(crossvalidation_lengths) if include_crossvalidation else [],
            "crossvalidation_seed_count": int(crossvalidation_seed_count) if include_crossvalidation else 0,
        },
        "counts": {
            "transfer_samples": len(raw_rows),
            "ensemble_summary_rows": len(summary_rows),
            "critical_scaling_rows": len(critical_rows),
            "crossvalidation_samples": len(cross_rows),
            "max_exponent_sum_residual": max_sum_residual,
        },
        "critical_mu_by_disorder_and_length": critical_drift,
        "threeway_spot_check_summary": cv_summary,
        "interpretation": (
            "The positive-mu critical estimates are finite-length, grid-interpolated zeros of the ensemble-mean "
            "largest Majorana Lyapunov exponent. Bootstrap intervals resample independent disorder seeds and "
            "preserve each seed's correlations across chemical potential. Their length drift is part of the result. "
            "The selected Pfaffian/reflection checks are finite-size cross-checks, not an independent thermodynamic "
            "phase-boundary proof."
        ),
        "limitations": [
            "Only the real-pairing, nearest-neighbour, spinless 1D Kitaev chain is studied.",
            "Disorder is iid uniform onsite scalar disorder; correlated, off-diagonal, and pairing disorder are not included.",
            "The recurrence exponent is estimated from finite prefixes; finite-length bias and rare-region effects remain possible.",
            "Critical estimates are interpolated on the supplied chemical-potential grid; grid spacing limits their resolution.",
            "Bootstrap intervals quantify seed-to-seed sampling uncertainty, not all systematic errors or the thermodynamic limit.",
            "The finite-size PBC/APBC Pfaffian switch and reflection determinant are undefined when their numerical gap/unitarity conditions fail.",
        ],
        "artifacts": {
            "transfer_csv": raw_csv.name,
            "lyapunov_summary_csv": summary_csv.name,
            "critical_mu_csv": critical_csv.name,
            "critical_mu_figure": figure_path.name,
            "threeway_spot_checks_csv": cross_csv.name if cross_csv else None,
        },
    }
    json_path = out / "stage16_disorder_finite_size_audit.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "summary": payload,
        "transfer_csv": str(raw_csv),
        "lyapunov_summary_csv": str(summary_csv),
        "critical_mu_csv": str(critical_csv),
        "figure": str(figure_path),
        "crossvalidation_csv": str(cross_csv) if cross_csv else None,
        "json": str(json_path),
    }


if __name__ == "__main__":
    result = run_stage16()
    summary = result["summary"]
    print(json.dumps({
        "counts": summary["counts"],
        "threeway_spot_check_summary": summary["threeway_spot_check_summary"],
        "critical_mu_by_disorder_and_length": summary["critical_mu_by_disorder_and_length"],
        "artifacts": {key: value for key, value in result.items() if key != "summary"},
    }, indent=2))
