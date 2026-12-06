"""Stage 17: focused finite-size scaling at the zero-chemical-potential line.

The study estimates the W at which the ensemble-mean largest zero-energy
Majorana Lyapunov exponent crosses zero at mu=0.  Disorder profiles are
nested in length and coupled across W by common standardized random numbers
(one iid U[-1,1] profile per seed, rescaled by W).  Seed-bootstrap resampling
uses the same seed indices across W and L, preserving those pairings.

This is a finite-size numerical estimate for the nearest-neighbour,
real-pairing spinless Kitaev chain with iid uniform onsite disorder.  It is
not a thermodynamic phase-boundary proof.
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
    kitaev_ring_pfaffian_parity_switch,
)
from qalc_scattering import kitaev_chain_reflection_diagnostic


def _increasing_finite(values: Iterable[float], name: str, *, minimum: float | None = None) -> tuple[float, ...]:
    vals = tuple(float(v) for v in values)
    if not vals or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} must be a non-empty finite sequence")
    if tuple(sorted(vals)) != vals or len(set(vals)) != len(vals):
        raise ValueError(f"{name} must be strictly increasing and unique")
    if minimum is not None and vals[0] < minimum:
        raise ValueError(f"{name} values must be >= {minimum}")
    return vals


def _batched_prefix_exponents(
    uniform_profiles: np.ndarray,
    disorder_amplitude: float,
    lengths: tuple[int, ...],
    *,
    hopping: float = 1.0,
    pairing: float = 0.5,
) -> dict[int, np.ndarray]:
    """Compute mu=0 exponents for many seed profiles using explicit 2x2 QR.

    `uniform_profiles` has shape (n_seed, max_length), with entries in [-1,1].
    All requested lengths are obtained during one pass over the longest prefix.
    The modified Gram-Schmidt QR uses positive diagonal norms, matching the
    scalar solver's absolute-R-diagonal exponent convention.
    """
    u = np.asarray(uniform_profiles, dtype=np.float64)
    if u.ndim != 2 or u.shape[0] < 1 or not np.all(np.isfinite(u)):
        raise ValueError("uniform_profiles must be a finite 2D array with at least one row")
    lengths = tuple(int(n) for n in lengths)
    if not lengths or tuple(sorted(set(lengths))) != lengths or lengths[0] < 4:
        raise ValueError("lengths must be increasing unique integers >= 4")
    if u.shape[1] < lengths[-1]:
        raise ValueError("uniform_profiles are shorter than the largest requested length")
    w, t, d = float(disorder_amplitude), float(hopping), float(pairing)
    if not math.isfinite(w) or w < 0 or not math.isfinite(t) or t == 0 or not math.isfinite(d) or d == 0:
        raise ValueError("disorder must be >=0; hopping and pairing must be finite and nonzero")
    t_abs, d_abs = abs(t), abs(d)
    denom = t_abs + d_abs
    if abs(t_abs - d_abs) <= 1e-12 * max(1.0, denom):
        raise ValueError("the 2x2 recurrence is singular for |hopping| = |pairing|")

    nseed = u.shape[0]
    # Q is stored by rows, but its columns are the orthonormal QR vectors.
    q00 = np.ones(nseed, dtype=np.float64)
    q01 = np.zeros(nseed, dtype=np.float64)
    q10 = np.zeros(nseed, dtype=np.float64)
    q11 = np.ones(nseed, dtype=np.float64)
    acc0 = np.zeros(nseed, dtype=np.float64)
    acc1 = np.zeros(nseed, dtype=np.float64)
    c = -(t_abs - d_abs) / denom
    snapshots: dict[int, np.ndarray] = {}
    length_set = set(lengths)

    for j in range(lengths[-1]):
        # For mu=0, the transfer matrix is [[V_j/(|t|+|D|), c], [1,0]].
        a00 = (w * u[:, j] / denom) * q00 + c * q10
        a01 = (w * u[:, j] / denom) * q01 + c * q11
        a10 = q00
        a11 = q01

        r11 = np.hypot(a00, a10)
        if np.any(r11 <= np.finfo(float).tiny):
            raise ArithmeticError("first QR column became numerically singular")
        nq00 = a00 / r11
        nq10 = a10 / r11
        r12 = nq00 * a01 + nq10 * a11
        v20 = a01 - r12 * nq00
        v21 = a11 - r12 * nq10
        r22 = np.hypot(v20, v21)
        if np.any(r22 <= np.finfo(float).tiny):
            raise ArithmeticError("second QR column became numerically singular")
        q00 = nq00
        q10 = nq10
        q01 = v20 / r22
        q11 = v21 / r22
        acc0 += np.log(r11)
        acc1 += np.log(r22)

        current_length = j + 1
        if current_length in length_set:
            e0 = acc0 / current_length
            e1 = acc1 / current_length
            largest = np.maximum(e0, e1)
            smallest = np.minimum(e0, e1)
            snapshots[current_length] = np.column_stack((largest, smallest))
    return snapshots


def _w_crossing(w_grid: np.ndarray, exponent_curve: np.ndarray) -> tuple[float | None, str, int]:
    """First interpolated W crossing from negative to nonnegative exponent."""
    y = np.asarray(exponent_curve, dtype=float)
    signs = np.sign(y)
    nonzero = signs[signs != 0]
    sign_changes = int(np.sum(nonzero[1:] != nonzero[:-1])) if len(nonzero) > 1 else 0
    if y[0] >= 0.0:
        return float(w_grid[0]), "NO_RESOLVED_TOPOLOGICAL_WINDOW_IN_SCAN", sign_changes
    for i in range(len(w_grid) - 1):
        if y[i] == 0.0:
            return float(w_grid[i]), "CROSSING_ON_GRID", sign_changes
        if y[i] < 0.0 <= y[i + 1]:
            if y[i + 1] == y[i]:
                return float(w_grid[i + 1]), "CROSSING_ON_GRID", sign_changes
            root = w_grid[i] - y[i] * (w_grid[i + 1] - w_grid[i]) / (y[i + 1] - y[i])
            return float(root), "INTERPOLATED_ZERO_CROSSING", sign_changes
    if y[-1] == 0.0:
        return float(w_grid[-1]), "CROSSING_ON_GRID", sign_changes
    return None, "CROSSING_BELOW_ZERO_OUTSIDE_SCAN", sign_changes


def run_stage17(
    output_dir: str | Path = "data/stage17",
    *,
    lengths=(256, 512, 1024, 2048, 4096),
    disorder_amplitudes=tuple(np.round(np.arange(3.25, 4.0001, 0.025), 6)),
    seeds=tuple(range(101, 229)),
    hopping=1.0,
    pairing=0.5,
    bootstrap_samples=5000,
    bootstrap_seed=20261130,
    zero_tolerance=0.03,
    include_threeway_spot_checks=True,
    crossvalidation_disorders=(3.50, 3.55, 3.60),
    crossvalidation_lengths=(64, 128),
    crossvalidation_seed_count=8,
    lead_coupling=0.8,
):
    """Run focused mu=0 finite-size scaling across W and independent seeds."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lengths = tuple(int(v) for v in lengths)
    if not lengths or tuple(sorted(set(lengths))) != lengths or lengths[0] < 8:
        raise ValueError("lengths must be strictly increasing unique integers >= 8")
    disorders = _increasing_finite(disorder_amplitudes, "disorder_amplitudes", minimum=0.0)
    raw_seed_values = tuple(seeds)
    if any(isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) for s in raw_seed_values):
        raise ValueError("seeds must be integers")
    seeds = tuple(int(s) for s in raw_seed_values)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("at least two unique independent seeds are required")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, (int, np.integer)) or int(bootstrap_samples) < 500:
        raise ValueError("bootstrap_samples must be an integer >= 500")
    if not math.isfinite(float(zero_tolerance)) or float(zero_tolerance) <= 0:
        raise ValueError("zero_tolerance must be finite and positive")
    if not math.isfinite(float(hopping)) or float(hopping) == 0 or not math.isfinite(float(pairing)) or float(pairing) == 0:
        raise ValueError("hopping and pairing must be finite and nonzero")
    if not math.isfinite(float(lead_coupling)) or float(lead_coupling) <= 0:
        raise ValueError("lead_coupling must be finite and positive")
    if include_threeway_spot_checks:
        cv_disorders = _increasing_finite(crossvalidation_disorders, "crossvalidation_disorders", minimum=0.0)
        if any(w not in disorders for w in cv_disorders):
            raise ValueError("crossvalidation_disorders must be included in disorder_amplitudes")
        cv_lengths = tuple(int(v) for v in crossvalidation_lengths)
        if not cv_lengths or tuple(sorted(set(cv_lengths))) != cv_lengths or cv_lengths[0] < 8 or cv_lengths[-1] > lengths[-1]:
            raise ValueError("crossvalidation_lengths must be increasing, unique, >=8 and <= max(lengths)")
        if isinstance(crossvalidation_seed_count, bool) or not 2 <= int(crossvalidation_seed_count) <= len(seeds):
            raise ValueError("crossvalidation_seed_count must be between 2 and the number of seeds")
    else:
        cv_disorders, cv_lengths = (), ()

    max_length = lengths[-1]
    # Common random numbers across W: same standardized profile per seed,
    # with the physical onsite potential obtained by multiplying by W.
    standardized = np.vstack([
        np.random.default_rng(seed).uniform(-1.0, 1.0, size=max_length)
        for seed in seeds
    ])
    values = np.empty((len(lengths), len(disorders), len(seeds)), dtype=np.float64)
    min_exp_sum_residual = math.inf
    max_exp_sum_residual = 0.0

    raw_rows: list[dict] = []
    for wi, disorder in enumerate(disorders):
        exponents_by_length = _batched_prefix_exponents(
            standardized, disorder, lengths, hopping=hopping, pairing=pairing
        )
        for li, length in enumerate(lengths):
            pair = exponents_by_length[length]
            largest = pair[:, 0]
            smallest = pair[:, 1]
            values[li, wi, :] = largest
            expected_sum = math.log(abs((abs(float(hopping)) - abs(float(pairing))) /
                                        (abs(float(hopping)) + abs(float(pairing)))))
            residuals = np.abs(largest + smallest - expected_sum)
            min_exp_sum_residual = min(min_exp_sum_residual, float(np.min(residuals)))
            max_exp_sum_residual = max(max_exp_sum_residual, float(np.max(residuals)))
            for si, seed in enumerate(seeds):
                exponent = float(largest[si])
                raw_rows.append({
                    "disorder_amplitude": disorder,
                    "n_sites": length,
                    "seed": seed,
                    "chemical_potential": 0.0,
                    "largest_lyapunov_exponent": exponent,
                    "smallest_lyapunov_exponent": float(smallest[si]),
                    "exponent_sum_residual": float(residuals[si]),
                    "sample_class": (
                        "TOPOLOGICAL_CANDIDATE" if exponent < -zero_tolerance else
                        "TRIVIAL_CANDIDATE" if exponent > zero_tolerance else
                        "NEAR_ZERO_UNRESOLVED"
                    ),
                })

    raw_path = out / "stage17_mu0_transfer_ensemble.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)

    rng = np.random.default_rng(int(bootstrap_seed))
    bootstrap_indices = rng.integers(0, len(seeds), size=(int(bootstrap_samples), len(seeds)))
    summary_rows: list[dict] = []
    crossing_rows: list[dict] = []
    for li, length in enumerate(lengths):
        mean_curve = values[li].mean(axis=1)
        boot_means = np.empty((int(bootstrap_samples), len(disorders)), dtype=np.float64)
        for wi in range(len(disorders)):
            sample = values[li, wi, :]
            boot_means[:, wi] = sample[bootstrap_indices].mean(axis=1)
            lo, hi = np.quantile(boot_means[:, wi], [0.025, 0.975])
            summary_rows.append({
                "disorder_amplitude": disorders[wi],
                "n_sites": length,
                "chemical_potential": 0.0,
                "mean_largest_lyapunov_exponent": float(mean_curve[wi]),
                "seed_standard_deviation": float(np.std(sample, ddof=1)),
                "bootstrap_95pct_ci_lower": float(lo),
                "bootstrap_95pct_ci_upper": float(hi),
                "topological_candidate_fraction": float(np.mean(sample < -zero_tolerance)),
                "trivial_candidate_fraction": float(np.mean(sample > zero_tolerance)),
                "near_zero_unresolved_fraction": float(np.mean(np.abs(sample) <= zero_tolerance)),
                "seed_count": len(seeds),
                "bootstrap_resamples": int(bootstrap_samples),
            })
        root, status, sign_changes = _w_crossing(np.asarray(disorders), mean_curve)
        boot_roots: list[float] = []
        no_window = 0
        above_scan = 0
        multi_crossing = 0
        for curve in boot_means:
            boot_root, boot_status, changes = _w_crossing(np.asarray(disorders), curve)
            multi_crossing += int(changes > 1)
            if boot_status == "NO_RESOLVED_TOPOLOGICAL_WINDOW_IN_SCAN":
                no_window += 1
            elif boot_status == "CROSSING_BELOW_ZERO_OUTSIDE_SCAN":
                above_scan += 1
            elif boot_root is not None:
                boot_roots.append(boot_root)
        if boot_roots:
            ci_low, ci_high = np.quantile(np.asarray(boot_roots), [0.025, 0.975])
        else:
            ci_low = ci_high = None
        crossing_rows.append({
            "n_sites": length,
            "mu": 0.0,
            "critical_disorder_estimate": root,
            "critical_estimate_status": status,
            "bootstrap_95pct_ci_lower_conditional_on_resolved_crossing": float(ci_low) if ci_low is not None else None,
            "bootstrap_95pct_ci_upper_conditional_on_resolved_crossing": float(ci_high) if ci_high is not None else None,
            "bootstrap_fraction_with_resolved_crossing": len(boot_roots) / float(bootstrap_samples),
            "bootstrap_fraction_no_resolved_window_in_scan": no_window / float(bootstrap_samples),
            "bootstrap_fraction_crossing_outside_scan": above_scan / float(bootstrap_samples),
            "bootstrap_fraction_with_multiple_sign_changes": multi_crossing / float(bootstrap_samples),
            "mean_curve_sign_changes": sign_changes,
            "seed_count": len(seeds),
            "bootstrap_resamples": int(bootstrap_samples),
        })

    summary_path = out / "stage17_mu0_lyapunov_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    crossing_path = out / "stage17_mu0_critical_disorder.csv"
    with crossing_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(crossing_rows[0]))
        writer.writeheader()
        writer.writerows(crossing_rows)

    # Compare disjoint halves of the seed bank to expose seed-set sensitivity.
    split = len(seeds) // 2
    seed_banks = (("seed_bank_A", tuple(range(split))),
                  ("seed_bank_B", tuple(range(split, len(seeds)))),
                  ("all_seeds", tuple(range(len(seeds)))))
    robustness_rows = []
    for li, length in enumerate(lengths):
        for bank_name, bank_indices in seed_banks:
            curve = values[li][:, list(bank_indices)].mean(axis=1)
            bank_root, bank_status, bank_changes = _w_crossing(np.asarray(disorders), curve)
            robustness_rows.append({
                "n_sites": length, "seed_bank": bank_name, "seed_count": len(bank_indices),
                "critical_disorder_estimate": bank_root, "critical_estimate_status": bank_status,
                "mean_curve_sign_changes": bank_changes,
            })
    robustness_path = out / "stage17_seed_bank_robustness.csv"
    with robustness_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(robustness_rows[0]))
        writer.writeheader()
        writer.writerows(robustness_rows)

    # Near-critical independent checks. Undefined outcomes are retained.
    cross_rows = []
    if include_threeway_spot_checks:
        selected_indices = np.linspace(0, len(seeds) - 1, int(crossvalidation_seed_count)).round().astype(int)
        cv_seeds = tuple(seeds[i] for i in selected_indices)
        for disorder in cv_disorders:
            for length in cv_lengths:
                for seed in cv_seeds:
                    profile = disorder * np.random.default_rng(seed).uniform(-1.0, 1.0, size=length)
                    reflection = kitaev_chain_reflection_diagnostic(
                        length, hopping=hopping, chemical_potential=0.0, pairing=pairing,
                        disorder_amplitude=disorder, disorder_seed=seed, disorder_profile=profile,
                        coupling=lead_coupling,
                    )
                    pfaffian = kitaev_ring_pfaffian_parity_switch(
                        length, hopping=hopping, chemical_potential=0.0, pairing=pairing,
                        disorder_amplitude=disorder, disorder_seed=seed, disorder_profile=profile,
                    )
                    transfer = kitaev_majorana_transfer_lyapunov(
                        hopping=hopping, chemical_potential=0.0, pairing=pairing,
                        disorder_amplitude=disorder, seed=seed, iterations=length,
                        disorder_profile=profile, zero_tolerance=zero_tolerance,
                    )
                    r = reflection["reflection_parity"]
                    p = pfaffian["periodic_antiperiodic_pfaffian_parity_switch"]
                    ti = transfer["majorana_transfer_index"]
                    all_defined = all(value in (-1, 1) for value in (r, p, ti))
                    cross_rows.append({
                        "disorder_amplitude": disorder, "n_sites": length, "seed": seed,
                        "chemical_potential": 0.0, "reflection_index": r,
                        "pfaffian_switch_index": p, "majorana_transfer_index": ti,
                        "all_three_defined": all_defined,
                        "all_three_agree": bool(all_defined and r == p == ti),
                        "reflection_unitarity_residual": reflection["reflection_unitarity_residual"],
                        "transmission_probability_frobenius": reflection["left_to_right_transmission_probability_frobenius"],
                        "largest_lyapunov_exponent": transfer["largest_lyapunov_exponent"],
                    })
        cross_path = out / "stage17_nearcritical_threeway_spotchecks.csv"
        with cross_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(cross_rows[0]))
            writer.writeheader()
            writer.writerows(cross_rows)
        defined = [row for row in cross_rows if row["all_three_defined"]]
        cross_summary = {
            "samples": len(cross_rows), "all_three_defined": len(defined),
            "all_three_agree_when_defined": sum(row["all_three_agree"] for row in defined),
            "reflection_defined": sum(row["reflection_index"] in (-1, 1) for row in cross_rows),
            "pfaffian_defined": sum(row["pfaffian_switch_index"] in (-1, 1) for row in cross_rows),
            "transfer_defined": sum(row["majorana_transfer_index"] in (-1, 1) for row in cross_rows),
        }
    else:
        cross_path = None
        cross_summary = {"samples": 0, "all_three_defined": 0, "all_three_agree_when_defined": 0,
                         "reflection_defined": 0, "pfaffian_defined": 0, "transfer_defined": 0}

    # Plot the mean exponent curves with seed-bootstrap confidence bands.
    fig, ax = plt.subplots(figsize=(8.4, 5.3))
    for li, length in enumerate(lengths):
        group = [r for r in summary_rows if r["n_sites"] == length]
        means = np.asarray([r["mean_largest_lyapunov_exponent"] for r in group])
        lo = np.asarray([r["bootstrap_95pct_ci_lower"] for r in group])
        hi = np.asarray([r["bootstrap_95pct_ci_upper"] for r in group])
        ax.plot(disorders, means, marker="o", markersize=3, linewidth=1.2, label=f"L={length}")
        ax.fill_between(disorders, lo, hi, alpha=0.12)
    ax.axhline(0.0, linewidth=0.9, linestyle="--")
    ax.set_xlabel("Onsite disorder amplitude W")
    ax.set_ylabel("Mean largest Majorana Lyapunov exponent at μ=0")
    ax.set_title("Stage 17: focused μ=0 disorder scaling")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    exponent_figure = out / "stage17_mu0_lyapunov_vs_disorder.png"
    fig.savefig(exponent_figure, dpi=180)
    plt.close(fig)

    # Plot critical-W estimates against inverse length, retaining conditional CIs.
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    inv_lengths, roots, lower, upper = [], [], [], []
    for row in crossing_rows:
        root = row["critical_disorder_estimate"]
        lo = row["bootstrap_95pct_ci_lower_conditional_on_resolved_crossing"]
        hi = row["bootstrap_95pct_ci_upper_conditional_on_resolved_crossing"]
        if root is not None:
            inv_lengths.append(1.0 / row["n_sites"])
            roots.append(root)
            lower.append(max(0.0, root - lo) if lo is not None else 0.0)
            upper.append(max(0.0, hi - root) if hi is not None else 0.0)
    if roots:
        ax.errorbar(inv_lengths, roots, yerr=np.asarray([lower, upper]), marker="o", capsize=3)
    ax.set_xlabel("1 / chain length")
    ax.set_ylabel("Estimated critical disorder Wc at μ=0")
    ax.set_title("Finite-size drift of the μ=0 disorder crossing")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    critical_figure = out / "stage17_mu0_critical_disorder_vs_inverse_length.png"
    fig.savefig(critical_figure, dpi=180)
    plt.close(fig)

    payload = {
        "stage": 17,
        "study": "Focused finite-size scaling of the mu=0 topological-to-trivial crossover in the disordered Kitaev chain",
        "model": {
            "hopping": float(hopping),
            "pairing": float(pairing),
            "chemical_potential": 0.0,
            "onsite_disorder": "iid uniform on [-W,W]",
            "common_random_numbers_across_W": True,
            "nested_prefixes_across_length": True,
        },
        "parameters": {
            "lengths": list(lengths),
            "disorder_amplitudes": list(disorders),
            "seeds": list(seeds),
            "bootstrap_samples": int(bootstrap_samples),
            "bootstrap_seed": int(bootstrap_seed),
            "zero_tolerance_for_sample_labels": float(zero_tolerance),
            "threeway_spot_checks_enabled": bool(include_threeway_spot_checks),
            "threeway_spot_check_disorders": list(cv_disorders),
            "threeway_spot_check_lengths": list(cv_lengths),
            "threeway_spot_check_seed_count": int(crossvalidation_seed_count) if include_threeway_spot_checks else 0,
            "lead_coupling": float(lead_coupling),
        },
        "counts": {
            "transfer_samples": len(raw_rows),
            "summary_rows": len(summary_rows),
            "critical_disorder_rows": len(crossing_rows),
            "max_exponent_sum_residual": max_exp_sum_residual,
            "min_exponent_sum_residual": min_exp_sum_residual,
        },
        "critical_disorder_by_length": crossing_rows,
        "disjoint_seed_bank_robustness": robustness_rows,
        "nearcritical_threeway_spot_check_summary": cross_summary,
        "interpretation": (
            "Each critical-W estimate is a linear interpolation of the first zero crossing of the finite-length "
            "ensemble-mean largest zero-energy Majorana Lyapunov exponent at mu=0. Confidence intervals are "
            "conditional on bootstrap resamples that resolve a crossing within the scanned W interval. The same "
            "seed identities are resampled across W, preserving common-random-number pairing. Disjoint half-seed "
            "bank estimates and selected finite-chain reflection/Pfaffian checks are included as robustness audits. "
            "Length drift and unresolved bootstrap outcomes must be considered; no thermodynamic critical disorder "
            "is established."
        ),
        "limitations": [
            "Only the real-pairing, nearest-neighbour, spinless Kitaev chain is studied.",
            "Disorder is iid uniform scalar onsite disorder; correlated and off-diagonal disorder are excluded.",
            "The zero-energy recurrence gives a finite-prefix Lyapunov estimate; rare-region and finite-size effects remain.",
            "The crossing is interpolated on a finite W grid and can be affected by non-monotone finite-sample curves.",
            "Seed-bootstrap intervals quantify sampling uncertainty, not systematic or thermodynamic-limit uncertainty.",
            "The common-random-number construction across W induces intentional correlations that are preserved in bootstrap resampling.",
        ],
        "artifacts": {
            "transfer_csv": raw_path.name,
            "summary_csv": summary_path.name,
            "critical_disorder_csv": crossing_path.name,
            "lyapunov_figure": exponent_figure.name,
            "critical_disorder_figure": critical_figure.name,
            "seed_bank_robustness_csv": robustness_path.name,
            "nearcritical_threeway_spotchecks_csv": cross_path.name if cross_path else None,
        },
    }
    json_path = out / "stage17_mu0_collapse_audit.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "summary": payload,
        "transfer_csv": str(raw_path),
        "summary_csv": str(summary_path),
        "critical_disorder_csv": str(crossing_path),
        "lyapunov_figure": str(exponent_figure),
        "critical_disorder_figure": str(critical_figure),
        "seed_bank_robustness_csv": str(robustness_path),
        "threeway_spotchecks_csv": str(cross_path) if cross_path else None,
        "json": str(json_path),
    }


if __name__ == "__main__":
    result = run_stage17()
    print(json.dumps({
        "counts": result["summary"]["counts"],
        "critical_disorder_by_length": result["summary"]["critical_disorder_by_length"],
        "artifacts": {key: value for key, value in result.items() if key != "summary"},
    }, indent=2))
