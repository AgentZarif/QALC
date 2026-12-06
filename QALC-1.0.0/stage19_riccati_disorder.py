"""Stage 19: projective Riccati cross-check and broader disorder ensembles.

The QR calculation estimates both exponents from a 2x2 matrix product. The
Riccati calculation propagates one homogeneous projective solution and its
logarithmic amplitude. Both are derived from the same scalar Majorana
recurrence, so their agreement is a numerical cross-check of implementation,
not an independent physical invariant.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stage18_disorder_universality import _batched_profile_prefix_exponents


def _model_specs():
    return (
        ("box_iid", "box_iid", None),
        ("gaussian_iid", "gaussian_iid", None),
        ("binary_iid", "binary_iid", None),
        ("gaussian_ar1_rho_p0p5", "gaussian_ar1", 0.5),
        ("gaussian_ar1_rho_p0p8", "gaussian_ar1", 0.8),
        ("gaussian_ar1_rho_m0p5", "gaussian_ar1", -0.5),
        ("gaussian_ar1_rho_m0p8", "gaussian_ar1", -0.8),
    )


def _standardized_profiles(seeds, max_length, model_kind, rho, model_index):
    """Generate nested stationary disorder profiles with theoretical variance one."""
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(model_index), 1909]))
        if model_kind == "box_iid":
            profile = rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), size=max_length)
        elif model_kind == "gaussian_iid":
            profile = rng.normal(0.0, 1.0, size=max_length)
        elif model_kind == "binary_iid":
            profile = rng.choice(np.asarray([-1.0, 1.0]), size=max_length)
        elif model_kind == "gaussian_ar1":
            if rho is None or not (-1.0 < rho < 1.0):
                raise ValueError("AR(1) rho must lie strictly between -1 and 1")
            innovations = rng.normal(0.0, 1.0, size=max_length)
            profile = np.empty(max_length, dtype=np.float64)
            profile[0] = rng.normal()
            innovation_scale = math.sqrt(1.0 - rho * rho)
            for j in range(1, max_length):
                profile[j] = rho * profile[j - 1] + innovation_scale * innovations[j]
        else:
            raise ValueError(f"unknown disorder model {model_kind!r}")
        rows.append(np.asarray(profile, dtype=np.float64))
    return np.vstack(rows)


def _batched_riccati_prefix_exponents(onsite_profiles, lengths, *, hopping=1.0, pairing=0.5):
    """Pole-safe projective Riccati growth estimates for many profiles.

    This does not construct or QR-factor a transfer-matrix basis. It propagates
    a single homogeneous pair (psi_j, psi_{j-1}), renormalizes the pair, and
    accumulates its log norm. The homogeneous pair is the pole-safe chart of
    r_j=psi_j/psi_{j-1}; crossing r=infinity is therefore well-defined.
    """
    profiles = np.asarray(onsite_profiles, dtype=np.float64)
    if profiles.ndim != 2 or profiles.shape[0] < 1 or not np.all(np.isfinite(profiles)):
        raise ValueError("onsite_profiles must be a finite 2D array with at least one row")
    lens = tuple(int(n) for n in lengths)
    if not lens or tuple(sorted(set(lens))) != lens or lens[0] < 4:
        raise ValueError("lengths must be increasing unique integers >= 4")
    if profiles.shape[1] < lens[-1]:
        raise ValueError("onsite_profiles are shorter than the largest requested length")
    t, d = float(hopping), float(pairing)
    if not math.isfinite(t) or t == 0.0 or not math.isfinite(d) or d == 0.0:
        raise ValueError("hopping and pairing must be finite and nonzero")
    denom = abs(t) + abs(d)
    if abs(abs(t) - abs(d)) <= 1.0e-12 * max(1.0, denom):
        raise ValueError("the 2x2 recurrence is singular for |hopping| = |pairing|")

    count = profiles.shape[0]
    psi = np.ones(count, dtype=np.float64)
    psi_prev = np.zeros(count, dtype=np.float64)
    log_amplitude = np.zeros(count, dtype=np.float64)
    snapshots = {}
    targets = set(lens)
    feedback = (abs(t) - abs(d)) / denom
    for j in range(lens[-1]):
        coefficient = profiles[:, j] / denom  # mu=0: -(mu - V_j)/(t+|Delta|)
        next_psi = coefficient * psi - feedback * psi_prev
        next_prev = psi
        scale = np.hypot(next_psi, next_prev)
        if np.any(~np.isfinite(scale)) or np.any(scale <= np.finfo(float).tiny):
            raise ArithmeticError("Riccati projective vector became numerically singular")
        log_amplitude += np.log(scale)
        psi = next_psi / scale
        psi_prev = next_prev / scale
        n = j + 1
        if n in targets:
            snapshots[n] = log_amplitude / float(n)
    return snapshots


def _crossing(x, y):
    y = np.asarray(y, dtype=np.float64)
    signs = np.sign(y)
    changes = int(np.sum(signs[1:][signs[1:] != 0] != signs[:-1][signs[1:] != 0])) if np.count_nonzero(signs) > 1 else 0
    if y[0] >= 0:
        return None, "NO_RESOLVED_TOPOLOGICAL_WINDOW_IN_SCAN", changes
    for i in range(len(x) - 1):
        if y[i] < 0.0 <= y[i + 1]:
            if y[i + 1] == y[i]:
                return float(x[i + 1]), "CROSSING_ON_GRID", changes
            root = x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
            return float(root), "INTERPOLATED_ZERO_CROSSING", changes
    return None, "CROSSING_ABOVE_SCAN", changes


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f"refusing to write empty dataset: {path}")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_stage19(
    output_dir="data/stage19",
    *,
    lengths=(128, 256, 512, 1024, 2048),
    disorder_standard_deviations=tuple(np.round(np.arange(1.30, 2.8001, 0.05), 6)),
    seeds=tuple(range(2001, 2049)),
    hopping=1.0,
    pairing=0.5,
    bootstrap_samples=2000,
    bootstrap_seed=20261130,
):
    """Compare QR and Riccati exponents across seven matched-variance models."""
    lens = tuple(lengths)
    if not lens or tuple(sorted(set(lens))) != lens or lens[0] < 64:
        raise ValueError("lengths must be increasing unique integers >= 64")
    sigmas = np.asarray(tuple(disorder_standard_deviations), dtype=np.float64)
    if sigmas.ndim != 1 or sigmas.size < 4 or not np.all(np.isfinite(sigmas)) or np.any(sigmas <= 0) or np.any(np.diff(sigmas) <= 0):
        raise ValueError("disorder standard deviations must be finite, positive, and strictly increasing")
    seeds = tuple(seeds)
    if len(seeds) < 8 or len(set(seeds)) != len(seeds) or any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) or int(s) < 0 for s in seeds):
        raise ValueError("seeds must be at least eight unique non-negative integers")
    if isinstance(bootstrap_samples, bool) or int(bootstrap_samples) < 500:
        raise ValueError("bootstrap_samples must be an integer >= 500")
    t, d = float(hopping), float(pairing)
    if not math.isfinite(t) or t == 0.0 or not math.isfinite(d) or d == 0.0:
        raise ValueError("hopping and pairing must be finite and nonzero")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = _model_specs()
    rng_boot = np.random.default_rng(int(bootstrap_seed))
    boot_indices = rng_boot.integers(0, len(seeds), size=(int(bootstrap_samples), len(seeds)))
    raw_rows, summary_rows, crossing_rows, profile_audit = [], [], [], []
    max_qr_riccati_difference = 0.0
    exponent_arrays = {}
    for model_index, (name, kind, rho) in enumerate(models):
        base = _standardized_profiles(seeds, lens[-1], kind, rho, model_index)
        lag = [np.corrcoef(row[:-1], row[1:])[0, 1] for row in base]
        profile_audit.append({
            "disorder_model": name,
            "theoretical_variance": 1.0,
            "mean_empirical_variance": float(np.mean(np.var(base, axis=1))),
            "std_empirical_variance": float(np.std(np.var(base, axis=1), ddof=1)),
            "mean_empirical_lag1_correlation": float(np.mean(lag)),
            "target_lag1_correlation": float(rho or 0.0),
            "seed_count": len(seeds),
            "max_length": lens[-1],
        })
        expanded = (sigmas[:, None, None] * base[None, :, :]).reshape(len(sigmas) * len(seeds), lens[-1])
        qr_by_length = _batched_profile_prefix_exponents(expanded, lens, hopping=t, pairing=d)
        riccati_by_length = _batched_riccati_prefix_exponents(expanded, lens, hopping=t, pairing=d)
        for li, n in enumerate(lens):
            qr_largest = qr_by_length[n][:, 0].reshape(len(sigmas), len(seeds))
            riccati_largest = riccati_by_length[n].reshape(len(sigmas), len(seeds))
            delta = np.abs(qr_largest - riccati_largest)
            max_qr_riccati_difference = max(max_qr_riccati_difference, float(np.max(delta)))
            exponent_arrays[(name, n)] = qr_largest
            for si, sigma in enumerate(sigmas):
                for seed_i, seed in enumerate(seeds):
                    raw_rows.append({
                        "disorder_model": name,
                        "n_sites": n,
                        "disorder_standard_deviation": float(sigma),
                        "seed": int(seed),
                        "qr_largest_lyapunov_exponent": float(qr_largest[si, seed_i]),
                        "riccati_largest_lyapunov_exponent": float(riccati_largest[si, seed_i]),
                        "absolute_qr_riccati_difference": float(delta[si, seed_i]),
                    })
                sample = qr_largest[si]
                boot_means = sample[boot_indices].mean(axis=1)
                summary_rows.append({
                    "disorder_model": name,
                    "n_sites": n,
                    "disorder_standard_deviation": float(sigma),
                    "mean_qr_largest_lyapunov_exponent": float(np.mean(sample)),
                    "sample_sd_across_seeds": float(np.std(sample, ddof=1)),
                    "bootstrap_95pct_ci_lower": float(np.quantile(boot_means, 0.025)),
                    "bootstrap_95pct_ci_upper": float(np.quantile(boot_means, 0.975)),
                    "mean_abs_qr_riccati_difference": float(np.mean(delta[si])),
                    "max_abs_qr_riccati_difference": float(np.max(delta[si])),
                })
            mean_curve = qr_largest.mean(axis=1)
            root, status, changes = _crossing(sigmas, mean_curve)
            boot_roots = []
            boot_statuses = []
            for indices in boot_indices:
                bcurve = qr_largest[:, indices].mean(axis=1)
                broot, bstatus, _ = _crossing(sigmas, bcurve)
                boot_statuses.append(bstatus)
                if broot is not None:
                    boot_roots.append(broot)
            resolved_fraction = len(boot_roots) / len(boot_indices)
            crossing_rows.append({
                "disorder_model": name,
                "n_sites": n,
                "critical_sigma": root,
                "critical_sigma_status": status,
                "mean_curve_sign_changes": changes,
                "bootstrap_resamples": int(bootstrap_samples),
                "bootstrap_resolved_crossing_fraction": float(resolved_fraction),
                "bootstrap_no_window_fraction": float(boot_statuses.count("NO_RESOLVED_TOPOLOGICAL_WINDOW_IN_SCAN") / len(boot_statuses)),
                "bootstrap_above_scan_fraction": float(boot_statuses.count("CROSSING_ABOVE_SCAN") / len(boot_statuses)),
                "bootstrap_95pct_ci_lower_conditional": float(np.quantile(boot_roots, 0.025)) if boot_roots else None,
                "bootstrap_95pct_ci_upper_conditional": float(np.quantile(boot_roots, 0.975)) if boot_roots else None,
            })

    raw_csv = out / "stage19_qr_riccati_ensemble.csv"
    summary_csv = out / "stage19_lyapunov_summary.csv"
    crossing_csv = out / "stage19_critical_sigma.csv"
    audit_csv = out / "stage19_profile_audit.csv"
    _write_csv(raw_csv, raw_rows)
    _write_csv(summary_csv, summary_rows)
    _write_csv(crossing_csv, crossing_rows)
    _write_csv(audit_csv, profile_audit)

    # Paired-by-seed-block bootstrap contrasts at the largest length.
    comparison_rows = []
    max_n = lens[-1]
    model_names = [spec[0] for spec in models]
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            left, right = model_names[i], model_names[j]
            arr_l, arr_r = exponent_arrays[(left, max_n)], exponent_arrays[(right, max_n)]
            # Interpolate each seed's zero crossing; compare only pairs where both resolve.
            roots_l, roots_r = [], []
            for seed_i in range(len(seeds)):
                rl, sl, _ = _crossing(sigmas, arr_l[:, seed_i])
                rr, sr, _ = _crossing(sigmas, arr_r[:, seed_i])
                if rl is not None and rr is not None:
                    roots_l.append(rl)
                    roots_r.append(rr)
            if len(roots_l) >= 8:
                diffs = np.asarray(roots_r) - np.asarray(roots_l)
                bidx = rng_boot.integers(0, len(diffs), size=(int(bootstrap_samples), len(diffs)))
                bmeans = diffs[bidx].mean(axis=1)
                comparison_rows.append({
                    "model_left": left, "model_right": right, "n_sites": max_n,
                    "paired_seed_crossings": len(diffs),
                    "mean_delta_sigma_right_minus_left": float(np.mean(diffs)),
                    "bootstrap_95pct_ci_lower": float(np.quantile(bmeans, 0.025)),
                    "bootstrap_95pct_ci_upper": float(np.quantile(bmeans, 0.975)),
                })
            else:
                comparison_rows.append({
                    "model_left": left, "model_right": right, "n_sites": max_n,
                    "paired_seed_crossings": len(roots_l),
                    "mean_delta_sigma_right_minus_left": None,
                    "bootstrap_95pct_ci_lower": None,
                    "bootstrap_95pct_ci_upper": None,
                })
    comparison_csv = out / "stage19_pairwise_crossing_comparisons.csv"
    _write_csv(comparison_csv, comparison_rows)

    # Plot ensemble-mean exponent curves for the longest chain.
    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    for name in model_names:
        rows = [r for r in summary_rows if r["disorder_model"] == name and r["n_sites"] == max_n]
        means = [r["mean_qr_largest_lyapunov_exponent"] for r in rows]
        lows = [r["bootstrap_95pct_ci_lower"] for r in rows]
        highs = [r["bootstrap_95pct_ci_upper"] for r in rows]
        ax.plot(sigmas, means, linewidth=1.2, label=name)
        ax.fill_between(sigmas, lows, highs, alpha=0.08)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Onsite disorder standard deviation σ")
    ax.set_ylabel("Mean largest Majorana Lyapunov exponent (μ=0)")
    ax.set_title(f"Stage 19: disorder law and correlation dependence (L={max_n})")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    exponent_figure = out / "stage19_disorder_lyapunov_comparison.png"
    fig.savefig(exponent_figure, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    for name in model_names:
        rows = [r for r in crossing_rows if r["disorder_model"] == name]
        xs, ys = [], []
        for row in rows:
            if row["critical_sigma"] is not None:
                xs.append(1.0 / row["n_sites"])
                ys.append(row["critical_sigma"])
        if ys:
            ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel("1 / chain length")
    ax.set_ylabel("Finite-size critical σ")
    ax.set_title("Stage 19: finite-size drift by disorder model")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    crossing_figure = out / "stage19_critical_sigma_vs_inverse_length.png"
    fig.savefig(crossing_figure, dpi=180)
    plt.close(fig)

    summary = {
        "stage": 19,
        "study": "Riccati-vs-QR numerical cross-check and binary/negative-correlation disorder comparison",
        "model": {
            "hopping": t,
            "pairing": d,
            "chemical_potential": 0.0,
            "variance": "All disorder models have theoretical onsite variance sigma^2.",
            "binary_iid": "Independent equiprobable values {-sigma,+sigma}.",
            "gaussian_ar1": "Stationary Gaussian AR(1), target lag-one correlation rho including negative rho.",
            "riccati_method": "Homogeneous projective propagation of the scalar second-order recurrence with log-amplitude normalization.",
            "qr_method": "Full 2x2 QR-stabilized transfer product, estimating both Lyapunov exponents.",
        },
        "parameters": {
            "lengths": list(lens),
            "disorder_standard_deviations": sigmas.tolist(),
            "seeds": [int(s) for s in seeds],
            "bootstrap_samples": int(bootstrap_samples),
            "bootstrap_seed": int(bootstrap_seed),
        },
        "profile_audit": profile_audit,
        "critical_sigma_by_model_and_length": crossing_rows,
        "pairwise_crossing_comparisons_at_max_length": comparison_rows,
        "counts": {
            "models": len(models),
            "seeds_per_model": len(seeds),
            "sigma_points": int(len(sigmas)),
            "lengths": len(lens),
            "transfer_samples": len(raw_rows),
            "max_abs_qr_riccati_difference": max_qr_riccati_difference,
        },
        "interpretation": (
            "The QR and Riccati calculations use the same underlying zero-energy Majorana recurrence but different numerical propagation strategies; their agreement is an implementation cross-check, not an independent physical invariant. "
            "Finite-size critical sigma values are first zero crossings of ensemble-mean largest exponents, and confidence intervals are conditional on resamples with resolved crossings. "
            "Binary and signed-correlation AR(1) results are model-specific finite-size estimates; they do not establish universality or a thermodynamic phase boundary."
        ),
        "limitations": [
            "Only the real nearest-neighbour spinless Kitaev chain at mu=0 is studied.",
            "All disorder processes have matched theoretical variance, but finite samples have empirical variance fluctuations.",
            "Positive and negative AR(1) correlations are short-range Markov correlations, not long-range disorder correlations.",
            "Critical points use linear interpolation on a finite sigma grid.",
            "Bootstrap uncertainty does not include finite-size or model uncertainty.",
            "Riccati and QR methods derive from the same recurrence and are not independent topological invariants.",
        ],
        "artifacts": {
            "raw_ensemble_csv": str(raw_csv),
            "lyapunov_summary_csv": str(summary_csv),
            "critical_sigma_csv": str(crossing_csv),
            "profile_audit_csv": str(audit_csv),
            "pairwise_comparisons_csv": str(comparison_csv),
            "exponent_figure": str(exponent_figure),
            "finite_size_figure": str(crossing_figure),
        },
    }
    json_path = out / "stage19_audit.json"
    json_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {
        "summary": summary,
        "raw_csv": str(raw_csv),
        "summary_csv": str(summary_csv),
        "crossing_csv": str(crossing_csv),
        "profile_audit_csv": str(audit_csv),
        "comparison_csv": str(comparison_csv),
        "exponent_figure": str(exponent_figure),
        "crossing_figure": str(crossing_figure),
        "json": str(json_path),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run the QALC Stage 19 Riccati/disorder audit")
    parser.add_argument("--output", default="data/stage19")
    parser.add_argument("--seeds", type=int, default=48)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    result = run_stage19(
        args.output,
        seeds=tuple(range(2001, 2001 + args.seeds)),
        bootstrap_samples=args.bootstrap,
    )
    print(json.dumps(result["summary"]["counts"], indent=2))
