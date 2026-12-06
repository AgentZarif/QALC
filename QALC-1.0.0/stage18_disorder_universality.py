"""Stage 18: disorder-distribution and correlation robustness of the mu=0 crossing.

Compares box and Gaussian iid onsite disorder with stationary Gaussian AR(1)
onsite disorder. Every ensemble has unit *theoretical* variance before being
multiplied by the common disorder standard deviation sigma. The disorder
amplitude is therefore reported in standard-deviation units, not the box
half-width W used in Stage 17 (W_box = sqrt(3) * sigma).

The same seed identities are resampled across sigma, length, and disorder
models. Profiles are stationary/nested prefixes. Results are finite-length
Lyapunov-crossing estimates, not thermodynamic critical points.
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


def _finite_increasing(values: Iterable[float], name: str, *, minimum: float | None = None) -> tuple[float, ...]:
    vals = tuple(float(v) for v in values)
    if not vals or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} must be a non-empty finite sequence")
    if tuple(sorted(vals)) != vals or len(set(vals)) != len(vals):
        raise ValueError(f"{name} must be strictly increasing and unique")
    if minimum is not None and vals[0] < minimum:
        raise ValueError(f"{name} values must be >= {minimum}")
    return vals


def _model_specs(correlations: tuple[float, ...]) -> tuple[tuple[str, str, float | None], ...]:
    specs: list[tuple[str, str, float | None]] = [
        ("box_iid", "box_iid", None),
        ("gaussian_iid", "gaussian_iid", None),
    ]
    for rho in correlations:
        token = f"{rho:.3f}".replace(".", "p")
        specs.append((f"gaussian_ar1_rho_{token}", "gaussian_ar1", rho))
    return tuple(specs)


def _standardized_profiles(
    seeds: tuple[int, ...], max_length: int, model: str, rho: float | None, model_index: int,
) -> np.ndarray:
    """Generate nested stationary profiles with unit theoretical variance."""
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(model_index), 1808]))
        if model == "box_iid":
            profile = rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), size=max_length)
        elif model == "gaussian_iid":
            profile = rng.normal(0.0, 1.0, size=max_length)
        elif model == "gaussian_ar1":
            if rho is None or not (0.0 < rho < 1.0):
                raise ValueError("AR(1) rho must be strictly between zero and one")
            noise = rng.normal(0.0, 1.0, size=max_length)
            profile = np.empty(max_length, dtype=np.float64)
            profile[0] = rng.normal()
            innovation_scale = math.sqrt(1.0 - rho * rho)
            for j in range(1, max_length):
                profile[j] = rho * profile[j - 1] + innovation_scale * noise[j]
        else:
            raise ValueError(f"unknown disorder model {model!r}")
        rows.append(np.asarray(profile, dtype=np.float64))
    return np.vstack(rows)


def _batched_profile_prefix_exponents(
    onsite_profiles: np.ndarray,
    lengths: tuple[int, ...],
    *, hopping: float = 1.0,
    pairing: float = 0.5,
    chemical_potential: float = 0.0,
) -> dict[int, np.ndarray]:
    """QR-stabilized Lyapunov exponents for actual onsite profiles.

    Input is shape (n_seed, max_length); columns in every requested length are
    prefixes of the same sample paths. Output rows are [largest, smallest].
    The implementation follows the scalar recurrence in qalc_kitaev_invariants.
    """
    profiles = np.asarray(onsite_profiles, dtype=np.float64)
    if profiles.ndim != 2 or profiles.shape[0] < 1 or not np.all(np.isfinite(profiles)):
        raise ValueError("onsite_profiles must be a finite 2D array with at least one row")
    lens = tuple(int(n) for n in lengths)
    if not lens or tuple(sorted(set(lens))) != lens or lens[0] < 4:
        raise ValueError("lengths must be increasing unique integers >= 4")
    if profiles.shape[1] < lens[-1]:
        raise ValueError("onsite_profiles are shorter than the largest requested length")
    t, d, mu = float(hopping), float(pairing), float(chemical_potential)
    if not math.isfinite(t) or t == 0 or not math.isfinite(d) or d == 0 or not math.isfinite(mu):
        raise ValueError("hopping, pairing, and chemical_potential must be finite; hopping/pairing nonzero")
    t_abs, d_abs = abs(t), abs(d)
    denom = t_abs + d_abs
    if abs(t_abs - d_abs) <= 1.0e-12 * max(1.0, denom):
        raise ValueError("the 2x2 recurrence is singular for |hopping| = |pairing|")

    nseed = profiles.shape[0]
    q00 = np.ones(nseed, dtype=np.float64)
    q01 = np.zeros(nseed, dtype=np.float64)
    q10 = np.zeros(nseed, dtype=np.float64)
    q11 = np.ones(nseed, dtype=np.float64)
    acc0 = np.zeros(nseed, dtype=np.float64)
    acc1 = np.zeros(nseed, dtype=np.float64)
    c = -(t_abs - d_abs) / denom
    snapshots: dict[int, np.ndarray] = {}
    length_set = set(lens)

    for j in range(lens[-1]):
        v = (profiles[:, j] - mu) / denom
        a00 = v * q00 + c * q10
        a01 = v * q01 + c * q11
        a10 = q00
        a11 = q01
        r11 = np.hypot(a00, a10)
        if np.any(r11 <= np.finfo(float).tiny):
            raise ArithmeticError("first QR column became numerically singular")
        nq00, nq10 = a00 / r11, a10 / r11
        r12 = nq00 * a01 + nq10 * a11
        v20, v21 = a01 - r12 * nq00, a11 - r12 * nq10
        r22 = np.hypot(v20, v21)
        if np.any(r22 <= np.finfo(float).tiny):
            raise ArithmeticError("second QR column became numerically singular")
        q00, q10 = nq00, nq10
        q01, q11 = v20 / r22, v21 / r22
        acc0 += np.log(r11)
        acc1 += np.log(r22)
        n = j + 1
        if n in length_set:
            e0, e1 = acc0 / n, acc1 / n
            snapshots[n] = np.column_stack((np.maximum(e0, e1), np.minimum(e0, e1)))
    return snapshots


def _crossing(x: np.ndarray, y: np.ndarray) -> tuple[float | None, str, int]:
    signs = np.sign(y)
    nz = signs[signs != 0]
    changes = int(np.sum(nz[1:] != nz[:-1])) if len(nz) > 1 else 0
    if y[0] >= 0:
        return None, "NO_RESOLVED_TOPOLOGICAL_WINDOW_IN_SCAN", changes
    for i in range(len(x) - 1):
        if y[i] < 0 <= y[i + 1]:
            if y[i + 1] == y[i]:
                return float(x[i + 1]), "CROSSING_ON_GRID", changes
            root = x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
            return float(root), "INTERPOLATED_ZERO_CROSSING", changes
    if y[-1] == 0:
        return float(x[-1]), "CROSSING_ON_GRID", changes
    return None, "CROSSING_ABOVE_SCAN", changes


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty dataset: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_stage18(
    output_dir: str | Path = "data/stage18",
    *,
    lengths=(256, 512, 1024, 2048),
    disorder_standard_deviations=tuple(np.round(np.arange(1.70, 2.8501, 0.025), 6)),
    seeds=tuple(range(1001, 1065)),
    correlations=(0.5, 0.8),
    hopping=1.0,
    pairing=0.5,
    bootstrap_samples=3000,
    bootstrap_seed=20261130,
    zero_tolerance=0.03,
    include_threeway_spot_checks=True,
    spotcheck_lengths=(64, 128),
    spotcheck_seed_count=8,
    lead_coupling=0.8,
):
    """Compare disorder distributions at matched variance and correlation."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_lengths = tuple(lengths)
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in raw_lengths):
        raise ValueError("lengths must be integers")
    lengths = tuple(int(x) for x in raw_lengths)
    if not lengths or tuple(sorted(set(lengths))) != lengths or lengths[0] < 8:
        raise ValueError("lengths must be increasing unique integers >= 8")
    sigmas = _finite_increasing(disorder_standard_deviations, "disorder_standard_deviations", minimum=0.0)
    if sigmas[0] <= 0:
        raise ValueError("disorder standard deviations must be strictly positive")
    raw_seeds = tuple(seeds)
    if any(isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) for s in raw_seeds):
        raise ValueError("seeds must be integers")
    seeds = tuple(int(s) for s in raw_seeds)
    if len(seeds) < 8 or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("at least eight unique non-negative integer seeds are required")
    if isinstance(bootstrap_seed, (bool, np.bool_)) or not isinstance(bootstrap_seed, (int, np.integer)) or int(bootstrap_seed) < 0:
        raise ValueError("bootstrap_seed must be a non-negative integer")
    corr = _finite_increasing(correlations, "correlations", minimum=0.0) if correlations else ()
    if any(rho <= 0.0 or rho >= 1.0 for rho in corr):
        raise ValueError("AR(1) correlations must be strictly between zero and one")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, (int, np.integer)) or int(bootstrap_samples) < 500:
        raise ValueError("bootstrap_samples must be an integer >= 500")
    if not math.isfinite(float(zero_tolerance)) or float(zero_tolerance) <= 0:
        raise ValueError("zero_tolerance must be finite and positive")
    t, d = float(hopping), float(pairing)
    if not math.isfinite(t) or t == 0 or not math.isfinite(d) or d == 0:
        raise ValueError("hopping and pairing must be finite and nonzero")
    if not math.isfinite(float(lead_coupling)) or float(lead_coupling) <= 0:
        raise ValueError("lead_coupling must be finite and positive")
    if include_threeway_spot_checks:
        cv_lengths = tuple(int(x) for x in spotcheck_lengths)
        if not cv_lengths or tuple(sorted(set(cv_lengths))) != cv_lengths or cv_lengths[0] < 8 or cv_lengths[-1] > lengths[-1]:
            raise ValueError("spotcheck_lengths must be increasing, unique, >=8 and <= max(lengths)")
        if isinstance(spotcheck_seed_count, bool) or not 2 <= int(spotcheck_seed_count) <= len(seeds):
            raise ValueError("spotcheck_seed_count must be between 2 and the number of seeds")
    else:
        cv_lengths = ()

    specs = _model_specs(corr)
    rng_boot = np.random.default_rng(int(bootstrap_seed))
    boot_indices = rng_boot.integers(0, len(seeds), size=(int(bootstrap_samples), len(seeds)))
    raw_rows: list[dict] = []
    summary_rows: list[dict] = []
    crossing_rows: list[dict] = []
    profile_audit_rows: list[dict] = []
    values_by_model: dict[str, np.ndarray] = {}
    profiles_by_model: dict[str, np.ndarray] = {}
    boot_roots_by_model: dict[str, dict[int, np.ndarray]] = {}

    for model_index, (model_name, model_kind, rho) in enumerate(specs):
        base_profiles = _standardized_profiles(seeds, lengths[-1], model_kind, rho, model_index)
        profiles_by_model[model_name] = base_profiles
        row_vars = np.var(base_profiles, axis=1, ddof=0)
        row_lags = np.asarray([
            np.corrcoef(row[:-1], row[1:])[0, 1] if np.std(row[:-1]) > 0 and np.std(row[1:]) > 0 else 0.0
            for row in base_profiles
        ])
        profile_audit_rows.append({
            "disorder_model": model_name,
            "theoretical_variance": 1.0,
            "mean_empirical_variance_full_prefix": float(np.mean(row_vars)),
            "std_empirical_variance_across_seeds": float(np.std(row_vars, ddof=1)),
            "mean_empirical_lag1_correlation": float(np.mean(row_lags)),
            "target_lag1_correlation": float(rho) if rho is not None else 0.0,
            "seed_count": len(seeds),
            "max_length": lengths[-1],
        })

        values = np.empty((len(lengths), len(sigmas), len(seeds)), dtype=np.float64)
        # Batch every (sigma, seed) trajectory in one QR pass per model. This
        # preserves the exact nested profiles while avoiding a Python time loop
        # for every individual disorder strength.
        expanded_profiles = (np.asarray(sigmas)[:, None, None] * base_profiles[None, :, :]).reshape(
            len(sigmas) * len(seeds), lengths[-1]
        )
        snapshots = _batched_profile_prefix_exponents(
            expanded_profiles, lengths, hopping=t, pairing=d
        )
        expected_sum = math.log(abs((abs(t) - abs(d)) / (abs(t) + abs(d))))
        for li, length in enumerate(lengths):
            pairs = snapshots[length].reshape(len(sigmas), len(seeds), 2)
            values[li, :, :] = pairs[:, :, 0]
            residual = np.abs(pairs[:, :, 0] + pairs[:, :, 1] - expected_sum)
            for sigma_idx, sigma in enumerate(sigmas):
                for seed_idx, seed in enumerate(seeds):
                    largest, smallest = float(pairs[sigma_idx, seed_idx, 0]), float(pairs[sigma_idx, seed_idx, 1])
                    raw_rows.append({
                        "disorder_model": model_name,
                        "disorder_standard_deviation": sigma,
                        "equivalent_box_halfwidth": math.sqrt(3.0) * sigma,
                        "n_sites": length,
                        "seed": seed,
                        "largest_lyapunov_exponent": largest,
                        "smallest_lyapunov_exponent": smallest,
                        "exponent_sum_residual": float(residual[sigma_idx, seed_idx]),
                        "sample_class": "TOPOLOGICAL_CANDIDATE" if largest < -zero_tolerance else
                                        "TRIVIAL_CANDIDATE" if largest > zero_tolerance else "NEAR_ZERO_UNRESOLVED",
                    })
        values_by_model[model_name] = values
        model_boot_roots: dict[int, np.ndarray] = {}

        for li, length in enumerate(lengths):
            curve = values[li].mean(axis=1)
            boot_means = np.empty((int(bootstrap_samples), len(sigmas)), dtype=np.float64)
            for si in range(len(sigmas)):
                sample = values[li, si, :]
                boot_means[:, si] = sample[boot_indices].mean(axis=1)
                lo, hi = np.quantile(boot_means[:, si], [0.025, 0.975])
                summary_rows.append({
                    "disorder_model": model_name,
                    "disorder_standard_deviation": sigmas[si],
                    "equivalent_box_halfwidth": math.sqrt(3.0) * sigmas[si],
                    "n_sites": length,
                    "mean_largest_lyapunov_exponent": float(curve[si]),
                    "seed_standard_deviation": float(np.std(sample, ddof=1)),
                    "bootstrap_95pct_ci_lower": float(lo),
                    "bootstrap_95pct_ci_upper": float(hi),
                    "topological_candidate_fraction": float(np.mean(sample < -zero_tolerance)),
                    "trivial_candidate_fraction": float(np.mean(sample > zero_tolerance)),
                    "near_zero_unresolved_fraction": float(np.mean(np.abs(sample) <= zero_tolerance)),
                    "seed_count": len(seeds),
                    "bootstrap_resamples": int(bootstrap_samples),
                })

            root, status, changes = _crossing(np.asarray(sigmas), curve)
            boot_roots = np.full(int(bootstrap_samples), np.nan, dtype=np.float64)
            no_window = above_scan = multi = 0
            for bi, boot_curve in enumerate(boot_means):
                b_root, b_status, b_changes = _crossing(np.asarray(sigmas), boot_curve)
                no_window += int(b_status == "NO_RESOLVED_TOPOLOGICAL_WINDOW_IN_SCAN")
                above_scan += int(b_status == "CROSSING_ABOVE_SCAN")
                multi += int(b_changes > 1)
                if b_root is not None and b_status in ("INTERPOLATED_ZERO_CROSSING", "CROSSING_ON_GRID"):
                    boot_roots[bi] = b_root
            finite_roots = boot_roots[np.isfinite(boot_roots)]
            ci = np.quantile(finite_roots, [0.025, 0.975]) if len(finite_roots) else (None, None)
            resolved = status in ("INTERPOLATED_ZERO_CROSSING", "CROSSING_ON_GRID") and root is not None
            crossing_rows.append({
                "disorder_model": model_name,
                "n_sites": length,
                "critical_disorder_standard_deviation": root if resolved else None,
                "critical_estimate_status": status,
                "bootstrap_95pct_ci_lower_conditional_on_resolved_crossing": float(ci[0]) if ci[0] is not None else None,
                "bootstrap_95pct_ci_upper_conditional_on_resolved_crossing": float(ci[1]) if ci[1] is not None else None,
                "bootstrap_fraction_with_resolved_crossing": len(finite_roots) / float(bootstrap_samples),
                "bootstrap_fraction_no_resolved_window_in_scan": no_window / float(bootstrap_samples),
                "bootstrap_fraction_crossing_above_scan": above_scan / float(bootstrap_samples),
                "bootstrap_fraction_with_multiple_sign_changes": multi / float(bootstrap_samples),
                "mean_curve_sign_changes": changes,
                "seed_count": len(seeds),
                "bootstrap_resamples": int(bootstrap_samples),
            })
            model_boot_roots[length] = boot_roots
        boot_roots_by_model[model_name] = model_boot_roots

    raw_path = out / "stage18_disorder_ensemble.csv"
    summary_path = out / "stage18_lyapunov_summary.csv"
    crossing_path = out / "stage18_critical_disorder.csv"
    audit_path = out / "stage18_disorder_profile_audit.csv"
    _write_csv(raw_path, raw_rows)
    _write_csv(summary_path, summary_rows)
    _write_csv(crossing_path, crossing_rows)
    _write_csv(audit_path, profile_audit_rows)

    # Paired seed-bootstrap differences for every pair of disorder models.
    # Each seed index is a resampling block across all model ensembles.
    comparison_rows = []
    from itertools import combinations
    for length in lengths:
        for (model_a, _, _), (model_b, _, _) in combinations(specs, 2):
            row_a = next(row for row in crossing_rows if row["disorder_model"] == model_a and row["n_sites"] == length)
            row_b = next(row for row in crossing_rows if row["disorder_model"] == model_b and row["n_sites"] == length)
            root_a = row_a["critical_disorder_standard_deviation"]
            root_b = row_b["critical_disorder_standard_deviation"]
            paired = boot_roots_by_model[model_a][length] - boot_roots_by_model[model_b][length]
            paired = paired[np.isfinite(paired)]
            lo, hi = np.quantile(paired, [0.025, 0.975]) if len(paired) else (None, None)
            comparison_rows.append({
                "model_A": model_a,
                "model_B": model_b,
                "n_sites": length,
                "model_A_sigma_c": root_a,
                "model_B_sigma_c": root_b,
                "sigma_c_difference_A_minus_B": (root_a - root_b) if root_a is not None and root_b is not None else None,
                "paired_bootstrap_95pct_ci_lower": float(lo) if lo is not None else None,
                "paired_bootstrap_95pct_ci_upper": float(hi) if hi is not None else None,
                "paired_bootstrap_fraction_both_crossings_resolved": len(paired) / float(bootstrap_samples),
            })
    comparison_path = out / "stage18_paired_model_comparisons.csv"
    _write_csv(comparison_path, comparison_rows)

    # Split-half seed-bank stability for the largest length.
    split = len(seeds) // 2
    bank_rows = []
    for model_name, _, _ in specs:
        values = values_by_model[model_name]
        li = len(lengths) - 1
        for bank, indices in (("A", np.arange(0, split)), ("B", np.arange(split, len(seeds))),
                              ("all", np.arange(len(seeds)))):
            curve = values[li][:, indices].mean(axis=1)
            root, status, changes = _crossing(np.asarray(sigmas), curve)
            bank_rows.append({
                "disorder_model": model_name, "n_sites": lengths[-1], "seed_bank": bank,
                "seed_count": len(indices),
                "critical_disorder_standard_deviation": root if status in ("INTERPOLATED_ZERO_CROSSING", "CROSSING_ON_GRID") else None,
                "critical_estimate_status": status, "mean_curve_sign_changes": changes,
            })
    bank_path = out / "stage18_seed_bank_robustness.csv"
    _write_csv(bank_path, bank_rows)

    # Independent finite-ring Pfaffian and open-chain reflection spot checks
    # use the identical disorder profile prefix. Undefined values are kept.
    cross_rows = []
    if include_threeway_spot_checks:
        seed_indices = np.linspace(0, len(seeds) - 1, int(spotcheck_seed_count)).round().astype(int)
        selected_sigmas = {}
        for model_name, _, _ in specs:
            row = next(r for r in crossing_rows if r["disorder_model"] == model_name and r["n_sites"] == lengths[-1])
            selected_sigmas[model_name] = row["critical_disorder_standard_deviation"]
            if selected_sigmas[model_name] is None:
                selected_sigmas[model_name] = sigmas[len(sigmas) // 2]
        for model_index, (model_name, _, _) in enumerate(specs):
            base = profiles_by_model[model_name]
            sigma = float(selected_sigmas[model_name])
            for n in cv_lengths:
                for seed_idx in seed_indices:
                    seed = seeds[int(seed_idx)]
                    profile = sigma * base[int(seed_idx), :n]
                    amplitude = float(np.max(np.abs(profile), initial=0.0)) + 1.0e-12
                    reflection = kitaev_chain_reflection_diagnostic(
                        n, hopping=t, chemical_potential=0.0, pairing=d,
                        disorder_amplitude=amplitude, disorder_seed=seed,
                        disorder_profile=profile, coupling=lead_coupling,
                    )
                    pfaffian = kitaev_ring_pfaffian_parity_switch(
                        n, hopping=t, chemical_potential=0.0, pairing=d,
                        disorder_amplitude=amplitude, disorder_seed=seed,
                        disorder_profile=profile,
                    )
                    transfer = kitaev_majorana_transfer_lyapunov(
                        hopping=t, chemical_potential=0.0, pairing=d,
                        disorder_amplitude=amplitude, seed=seed, iterations=n,
                        disorder_profile=profile, zero_tolerance=zero_tolerance,
                    )
                    r = reflection["reflection_parity"]
                    p = pfaffian["periodic_antiperiodic_pfaffian_parity_switch"]
                    ti = transfer["majorana_transfer_index"]
                    defined = all(v in (-1, 1) for v in (r, p, ti))
                    cross_rows.append({
                        "disorder_model": model_name,
                        "disorder_standard_deviation": sigma,
                        "n_sites": n, "seed": seed,
                        "reflection_index": r, "pfaffian_switch_index": p,
                        "majorana_transfer_index": ti,
                        "all_three_defined": defined,
                        "all_three_agree": bool(defined and r == p == ti),
                        "reflection_unitarity_residual": reflection["reflection_unitarity_residual"],
                        "transmission_probability_frobenius": reflection["left_to_right_transmission_probability_frobenius"],
                        "largest_lyapunov_exponent": transfer["largest_lyapunov_exponent"],
                    })
        cross_path = out / "stage18_threeway_spotchecks.csv"
        _write_csv(cross_path, cross_rows)
        fully = [r for r in cross_rows if r["all_three_defined"]]
        cross_summary = {
            "samples": len(cross_rows),
            "all_three_defined": len(fully),
            "all_three_agree_when_defined": sum(bool(r["all_three_agree"]) for r in fully),
            "reflection_defined": sum(r["reflection_index"] in (-1, 1) for r in cross_rows),
            "pfaffian_defined": sum(r["pfaffian_switch_index"] in (-1, 1) for r in cross_rows),
            "transfer_defined": sum(r["majorana_transfer_index"] in (-1, 1) for r in cross_rows),
        }
    else:
        cross_path = None
        cross_summary = {"samples": 0, "all_three_defined": 0, "all_three_agree_when_defined": 0,
                         "reflection_defined": 0, "pfaffian_defined": 0, "transfer_defined": 0}

    # Mean-exponent curves at largest length, one curve per distribution.
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    last_li = len(lengths) - 1
    for model_name, _, _ in specs:
        rows = [r for r in summary_rows if r["disorder_model"] == model_name and r["n_sites"] == lengths[-1]]
        means = np.asarray([r["mean_largest_lyapunov_exponent"] for r in rows])
        lo = np.asarray([r["bootstrap_95pct_ci_lower"] for r in rows])
        hi = np.asarray([r["bootstrap_95pct_ci_upper"] for r in rows])
        ax.plot(sigmas, means, marker="o", markersize=2.5, linewidth=1.2, label=model_name)
        ax.fill_between(sigmas, lo, hi, alpha=0.11)
    ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--")
    ax.set_xlabel("Onsite disorder standard deviation σ (matched across models)")
    ax.set_ylabel("Mean largest Majorana Lyapunov exponent at μ=0")
    ax.set_title(f"Stage 18: disorder distribution comparison (L={lengths[-1]})")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    exponent_figure = out / "stage18_distribution_lyapunov_comparison.png"
    fig.savefig(exponent_figure, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for model_name, _, _ in specs:
        rows = [r for r in crossing_rows if r["disorder_model"] == model_name]
        xs, ys, lows, highs = [], [], [], []
        for row in rows:
            root = row["critical_disorder_standard_deviation"]
            lo = row["bootstrap_95pct_ci_lower_conditional_on_resolved_crossing"]
            hi = row["bootstrap_95pct_ci_upper_conditional_on_resolved_crossing"]
            if root is not None:
                xs.append(1.0 / row["n_sites"])
                ys.append(root)
                lows.append(root - lo if lo is not None else 0.0)
                highs.append(hi - root if hi is not None else 0.0)
        if ys:
            ax.errorbar(xs, ys, yerr=np.asarray([lows, highs]), marker="o", capsize=3, label=model_name)
    ax.set_xlabel("1 / chain length")
    ax.set_ylabel("Estimated critical disorder standard deviation σc")
    ax.set_title("Stage 18: distribution-dependent finite-size crossing")
    ax.grid(True, alpha=0.25)
    if ax.lines:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    crossing_figure = out / "stage18_critical_sigma_vs_inverse_length.png"
    fig.savefig(crossing_figure, dpi=180)
    plt.close(fig)

    payload = {
        "stage": 18,
        "study": "Matched-variance disorder-distribution and correlation robustness of the mu=0 Kitaev-chain Lyapunov crossing",
        "model": {
            "hopping": t, "pairing": d, "chemical_potential": 0.0,
            "disorder_parameter": "onsite disorder standard deviation sigma",
            "box_iid": "uniform[-sqrt(3)*sigma, +sqrt(3)*sigma], variance sigma^2",
            "gaussian_iid": "normal(0,sigma^2)",
            "gaussian_ar1": "stationary Gaussian AR(1), unit variance before sigma scaling, target lag-1 correlation rho",
            "common_random_numbers": "seed indices are paired across sigma, length, and model bootstrap comparisons; profiles are nested prefixes",
        },
        "parameters": {
            "lengths": list(lengths), "disorder_standard_deviations": list(sigmas), "seeds": list(seeds),
            "correlations": list(corr), "bootstrap_samples": int(bootstrap_samples),
            "bootstrap_seed": int(bootstrap_seed), "zero_tolerance": float(zero_tolerance),
            "threeway_spot_checks_enabled": bool(include_threeway_spot_checks),
            "spotcheck_lengths": list(cv_lengths), "spotcheck_seed_count": int(spotcheck_seed_count) if include_threeway_spot_checks else 0,
            "lead_coupling": float(lead_coupling),
        },
        "profile_audit": profile_audit_rows,
        "critical_disorder_by_model_and_length": crossing_rows,
        "paired_model_comparisons": comparison_rows,
        "seed_bank_robustness_at_max_length": bank_rows,
        "threeway_spotcheck_summary": cross_summary,
        "counts": {
            "transfer_samples": len(raw_rows), "summary_rows": len(summary_rows),
            "critical_rows": len(crossing_rows), "paired_comparison_rows": len(comparison_rows),
            "max_exponent_sum_residual": max(float(r["exponent_sum_residual"]) for r in raw_rows),
        },
        "interpretation": (
            "Critical sigma estimates are first interpolated zero crossings of finite-length ensemble-mean largest "
            "zero-energy Majorana Lyapunov exponents. Box, Gaussian, and stationary Gaussian AR(1) potentials have "
            "the same theoretical onsite variance at fixed sigma; AR(1) models differ by spatial correlation. "
            "Bootstrap intervals resample matched seed identities and are conditional on resolved crossings. "
            "Differences are finite-size, model-specific estimates; no thermodynamic phase boundary or universality "
            "claim follows from these calculations alone."
        ),
        "limitations": [
            "Only the real-pairing nearest-neighbour spinless Kitaev chain at mu=0 is considered.",
            "Gaussian AR(1) processes test positive short-range correlations only; they are not long-range correlated disorder.",
            "Finite sample paths have empirical variances that fluctuate around the common theoretical variance.",
            "Crossings are linearly interpolated on a finite sigma grid; multiple crossings are counted and reported.",
            "Seed-bootstrap uncertainty does not include systematic finite-size or model uncertainty.",
            "The three-way reflection/Pfaffian/transfer audit is a finite-size spot check; undefined values are retained.",
        ],
        "artifacts": {
            "transfer_csv": raw_path.name, "summary_csv": summary_path.name,
            "critical_csv": crossing_path.name, "profile_audit_csv": audit_path.name,
            "paired_comparisons_csv": comparison_path.name, "seed_bank_csv": bank_path.name,
            "threeway_csv": cross_path.name if cross_path else None,
            "lyapunov_figure": exponent_figure.name, "critical_figure": crossing_figure.name,
        },
    }
    json_path = out / "stage18_disorder_universality_audit.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "summary": payload, "transfer_csv": str(raw_path), "summary_csv": str(summary_path),
        "critical_csv": str(crossing_path), "profile_audit_csv": str(audit_path),
        "paired_comparisons_csv": str(comparison_path), "seed_bank_csv": str(bank_path),
        "threeway_csv": str(cross_path) if cross_path else None,
        "lyapunov_figure": str(exponent_figure), "critical_figure": str(crossing_figure),
        "json": str(json_path),
    }


if __name__ == "__main__":
    result = run_stage18()
    print(json.dumps({
        "counts": result["summary"]["counts"],
        "critical_disorder_by_model_and_length": result["summary"]["critical_disorder_by_model_and_length"],
        "paired_model_comparisons": result["summary"]["paired_model_comparisons"],
        "threeway_spotcheck_summary": result["summary"]["threeway_spotcheck_summary"],
        "artifacts": {key: value for key, value in result.items() if key != "summary"},
    }, indent=2))
