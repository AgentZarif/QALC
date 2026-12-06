"""Stage 20: test the Kitaev-to-Anderson reduction and weak-disorder prediction."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:  # Optional speedup; the NumPy fallback remains dependency-free.
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - exercised in minimal installations
    njit = None
    NUMBA_AVAILABLE = False

from qalc_anderson_perturbation import (
    ar1_power_spectrum,
    kitaev_to_anderson_parameters,
    weak_disorder_born_prediction,
)
from stage19_riccati_disorder import _model_specs, _standardized_profiles
from stage18_disorder_universality import _batched_profile_prefix_exponents


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f"refusing to write an empty dataset: {path}")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if NUMBA_AVAILABLE:
    @njit(cache=True)
    def _anderson_projective_numba(base, sigmas, mu, j_eff, lengths):
        n_sigma = sigmas.size
        n_seed = base.shape[0]
        max_length = lengths[-1]
        out = np.empty((lengths.size, n_sigma, n_seed), dtype=np.float64)
        for si in range(n_sigma):
            for seed_i in range(n_seed):
                phi = 1.0
                previous = 0.0
                log_norm = 0.0
                target_i = 0
                for site in range(max_length):
                    next_phi = ((sigmas[si] * base[seed_i, site] - mu) / j_eff) * phi - previous
                    next_previous = phi
                    scale = math.sqrt(next_phi * next_phi + next_previous * next_previous)
                    if not math.isfinite(scale) or scale <= np.finfo(np.float64).tiny:
                        raise ArithmeticError("Anderson projective vector became singular")
                    log_norm += math.log(scale)
                    phi = next_phi / scale
                    previous = next_previous / scale
                    n = site + 1
                    if target_i < lengths.size and n == lengths[target_i]:
                        out[target_i, si, seed_i] = log_norm / float(n)
                        target_i += 1
        return out
else:
    _anderson_projective_numba = None


def _batched_anderson_projective(profiles, *, disorder_std, chemical_potential,
                                 effective_hopping, lengths):
    """Direct Anderson-equation projective growth, batched over profiles/sigmas.

    This is intentionally implemented in the transformed symmetric equation,
    rather than reusing QALC's Kitaev transfer matrices.
    """
    base = np.asarray(profiles, dtype=np.float64)
    sig = np.asarray(disorder_std, dtype=np.float64)
    if base.ndim != 2 or not np.all(np.isfinite(base)):
        raise ValueError("profiles must be a finite 2D array")
    if sig.ndim != 1 or np.any(~np.isfinite(sig)) or np.any(sig < 0):
        raise ValueError("disorder_std must be a finite nonnegative 1D array")
    targets = tuple(int(n) for n in lengths)
    if not targets or tuple(sorted(set(targets))) != targets or targets[0] < 4:
        raise ValueError("lengths must be increasing unique integers >= 4")
    if base.shape[1] < targets[-1]:
        raise ValueError("profiles are shorter than maximum requested length")
    j_eff = float(effective_hopping)
    mu = float(chemical_potential)
    if not math.isfinite(j_eff) or j_eff <= 0 or not math.isfinite(mu):
        raise ValueError("effective_hopping must be positive and mu finite")
    if _anderson_projective_numba is not None:
        result = _anderson_projective_numba(
            np.ascontiguousarray(base), np.ascontiguousarray(sig), mu, j_eff,
            np.asarray(targets, dtype=np.int64),
        )
        return {n: result[i] for i, n in enumerate(targets)}

    v = (sig[:, None, None] * base[None, :, :]).reshape(len(sig) * base.shape[0], base.shape[1])
    count = v.shape[0]
    phi = np.ones(count, dtype=np.float64)
    previous = np.zeros(count, dtype=np.float64)
    log_norm = np.zeros(count, dtype=np.float64)
    snapshots = {}
    target_set = set(targets)
    for site in range(targets[-1]):
        next_phi = ((v[:, site] - mu) / j_eff) * phi - previous
        next_previous = phi
        scale = np.hypot(next_phi, next_previous)
        if np.any(~np.isfinite(scale)) or np.any(scale <= np.finfo(float).tiny):
            raise ArithmeticError("Anderson projective vector became singular")
        log_norm += np.log(scale)
        phi = next_phi / scale
        previous = next_previous / scale
        n = site + 1
        if n in target_set:
            snapshots[n] = (log_norm / float(n)).reshape(len(sig), base.shape[0]).copy()
    return snapshots


def _model_spectral_density(model_kind, rho, wave_number):
    if model_kind == "gaussian_ar1":
        return ar1_power_spectrum(rho, 2.0 * wave_number)
    return 1.0


def run_stage20(output_dir="data/stage20", *,
                lengths=(4096, 8192, 16384),
                disorder_standard_deviations=(0.025, 0.04, 0.055, 0.07, 0.085, 0.10, 0.12, 0.14),
                seeds=tuple(range(4101, 4165)),
                hopping=1.0, pairing=0.5,
                k_over_pi_values=(0.655, 0.677, 0.760),
                fit_sigma_max=0.12,
                bootstrap_samples=2000, bootstrap_seed=20261130):
    """Compare direct Anderson numerical gamma to its generic-energy Born term."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lens = tuple(int(n) for n in lengths)
    if not lens or tuple(sorted(set(lens))) != lens or lens[0] < 128:
        raise ValueError("lengths must be increasing unique integers >= 128")
    sigmas = np.asarray(tuple(disorder_standard_deviations), dtype=np.float64)
    if sigmas.ndim != 1 or sigmas.size < 5 or np.any(~np.isfinite(sigmas)) or np.any(sigmas <= 0) or np.any(np.diff(sigmas) <= 0):
        raise ValueError("disorder standard deviations must be positive and strictly increasing")
    seed_values = tuple(int(s) for s in seeds)
    if len(seed_values) < 16 or len(set(seed_values)) != len(seed_values) or any(s < 0 for s in seed_values):
        raise ValueError("at least 16 unique nonnegative seeds required")
    if int(bootstrap_samples) < 500:
        raise ValueError("bootstrap_samples must be >= 500")
    k_values = tuple(float(x) for x in k_over_pi_values)
    if len(k_values) < 2 or any(not (0.0 < x < 1.0) for x in k_values):
        raise ValueError("provide at least two k/pi values strictly inside (0,1)")
    t, d = abs(float(hopping)), abs(float(pairing))
    if not (t > d > 0.0):
        raise ValueError("Stage 20 requires |hopping| > |pairing| > 0")
    fit_idx = np.flatnonzero(sigmas <= float(fit_sigma_max))
    if len(fit_idx) < 4:
        raise ValueError("fit_sigma_max must include at least four disorder strengths")
    j_eff = math.sqrt(t*t - d*d)
    clean_offset = 0.5 * math.log((t-d)/(t+d))
    mus = tuple(-2.0*j_eff*math.cos(math.pi*kval) for kval in k_values)
    boot_rng = np.random.default_rng(int(bootstrap_seed))
    boot_indices = boot_rng.integers(0, len(seed_values), size=(int(bootstrap_samples), len(seed_values)))
    raw_rows, summary_rows, theory_rows, fit_rows, profile_audit_rows = [], [], [], [], []
    values_by_model_mu = {}
    profile_models = {}

    specs = _model_specs()
    for model_index, (model_name, model_kind, rho) in enumerate(specs):
        base = _standardized_profiles(seed_values, lens[-1], model_kind, rho, model_index)
        profile_models[model_name] = base
        lag1 = np.mean([np.corrcoef(row[:-1], row[1:])[0, 1] for row in base])
        profile_audit_rows.append({
            "model": model_name, "target_variance": 1.0,
            "mean_empirical_variance": float(np.mean(np.var(base, axis=1))),
            "std_empirical_variance": float(np.std(np.var(base, axis=1), ddof=1)),
            "mean_empirical_lag1_correlation": float(lag1), "target_lag1_correlation": float(rho or 0.0),
            "seed_count": len(seed_values), "max_length": lens[-1],
        })
        for mu_index, (kval, mu) in enumerate(zip(k_values, mus)):
            params = kitaev_to_anderson_parameters(hopping=t, pairing=d, chemical_potential=mu)
            if not params["inside_clean_anderson_band"]:
                raise RuntimeError("chosen k produced a point outside the Anderson band")
            spec = _model_spectral_density(model_kind, rho, math.pi*kval)
            prediction_records = [
                weak_disorder_born_prediction(disorder_std=sigma, hopping=t, pairing=d,
                    chemical_potential=mu, normalized_spectral_density=spec)
                for sigma in sigmas
            ]
            if not all(record["generic_energy_formula_applicable"] for record in prediction_records):
                raise ValueError(
                    f"k/pi={kval:.12g} is at/near a flagged band, band-edge, or low-denominator resonance"
                )
            predicted = np.asarray([record["born_anderson_lyapunov_exponent"] for record in prediction_records])
            theory_rows.append({
                "model": model_name, "rho": rho, "mu": mu, "k_over_pi": kval,
                "spectral_density_at_2k": spec,
                "born_coefficient_per_sigma_squared": float(predicted[0]/(sigmas[0]**2)),
                "nearest_low_denominator_rational": prediction_records[0]["nearest_rational_k_over_pi_denominator_le_16"],
                "distance_to_nearest_low_denominator_rational": prediction_records[0]["distance_to_nearest_low_denominator_rational"],
                "clean_majorana_offset": clean_offset,
                "formula_applicable_generic_energy": bool(prediction_records[0]["generic_energy_formula_applicable"]),
            })
            snapshots = _batched_anderson_projective(
                base, disorder_std=sigmas, chemical_potential=mu,
                effective_hopping=j_eff, lengths=lens
            )
            values = np.stack([snapshots[n] for n in lens], axis=0)
            values_by_model_mu[(model_name, mu_index)] = values
            for li, n in enumerate(lens):
                for si, sigma in enumerate(sigmas):
                    sample = values[li, si]
                    mean = float(np.mean(sample))
                    sd = float(np.std(sample, ddof=1))
                    summary_rows.append({
                        "model": model_name, "rho": rho, "mu": mu, "k_over_pi": kval,
                        "sigma": float(sigma), "n_sites": n, "seed_count": len(seed_values),
                        "mean_anderson_lyapunov": mean, "std_across_seeds": sd,
                        "standard_error": sd/math.sqrt(len(seed_values)),
                        "born_prediction": float(predicted[si]),
                        "prediction_residual": mean-float(predicted[si]),
                        "mean_majorana_lyapunov_via_mapping": clean_offset+mean,
                    })
                    for seed, value in zip(seed_values, sample):
                        raw_rows.append({
                            "model": model_name, "rho": rho, "mu": mu, "k_over_pi": kval,
                            "sigma": float(sigma), "n_sites": n, "seed": seed,
                            "anderson_lyapunov": float(value),
                            "born_prediction": float(predicted[si]),
                            "majorana_lyapunov_via_mapping": clean_offset+float(value),
                        })

            # Fit gamma = c2 sigma^2 + c4 sigma^4.  The c4 term prevents
            # finite-sigma curvature from biasing the asymptotic Born coefficient.
            x = sigmas[fit_idx]**2
            design = np.column_stack((x, x*x))
            y_seed = values[-1, fit_idx, :]
            coefficients = np.linalg.lstsq(design, y_seed, rcond=None)[0]
            sample_c2, sample_c4 = coefficients[0], coefficients[1]
            boot_coefficients = np.empty((int(bootstrap_samples), 2), dtype=np.float64)
            for bi, indices in enumerate(boot_indices):
                y = np.mean(y_seed[:, indices], axis=1)
                boot_coefficients[bi] = np.linalg.lstsq(design, y, rcond=None)[0]
            boot_c2 = boot_coefficients[:, 0]
            boot_c4 = boot_coefficients[:, 1]
            theory_c2 = float(predicted[0]/(sigmas[0]**2))
            fit_rows.append({
                "model": model_name, "rho": rho, "mu": mu, "k_over_pi": kval,
                "n_sites": lens[-1], "fit_sigma_max": float(np.max(sigmas[fit_idx])),
                "fit_point_count": int(len(fit_idx)), "fit_form": "gamma = c2*sigma^2 + c4*sigma^4",
                "observed_c2": float(np.mean(sample_c2)),
                "observed_c2_bootstrap_low95": float(np.quantile(boot_c2, 0.025)),
                "observed_c2_bootstrap_high95": float(np.quantile(boot_c2, 0.975)),
                "observed_c4": float(np.mean(sample_c4)),
                "observed_c4_bootstrap_low95": float(np.quantile(boot_c4, 0.025)),
                "observed_c4_bootstrap_high95": float(np.quantile(boot_c4, 0.975)),
                "born_c2": theory_c2,
                "relative_c2_error": float((np.mean(sample_c2)-theory_c2)/theory_c2),
                "born_inside_seed_bootstrap_95_interval": bool(
                    np.quantile(boot_c2, 0.025) <= theory_c2 <= np.quantile(boot_c2, 0.975)
                ),
            })

    # Independent mapping audit: compare direct Anderson exponent to Majorana QR
    # exponent minus the exact clean offset for matched short/medium samples.
    mapping_rows = []
    check_seed_count = min(8, len(seed_values))
    check_sigma_idx = sorted(set((0, len(sigmas)//2, len(sigmas)-1)))
    for model_index, (model_name, model_kind, rho) in enumerate(specs):
        base = profile_models[model_name][:check_seed_count]
        for mu_index, (kval, mu) in enumerate(zip(k_values, mus)):
            params = kitaev_to_anderson_parameters(hopping=t, pairing=d, chemical_potential=mu)
            for si in check_sigma_idx:
                sigma = float(sigmas[si])
                profiles = sigma*base
                qr = _batched_profile_prefix_exponents(profiles, (lens[-1],), hopping=t, pairing=d, chemical_potential=mu)[lens[-1]][:, 0]
                direct = _batched_anderson_projective(base, disorder_std=(sigma,), chemical_potential=mu,
                    effective_hopping=j_eff, lengths=(lens[-1],))[lens[-1]][0]
                delta = qr-clean_offset-direct
                for seed, qrv, dv, diff in zip(seed_values[:check_seed_count], qr, direct, delta):
                    mapping_rows.append({
                        "model": model_name, "mu": mu, "k_over_pi": kval,
                        "sigma": sigma, "n_sites": lens[-1], "seed": seed,
                        "majorana_qr_exponent": float(qrv),
                        "majorana_clean_offset": clean_offset,
                        "direct_anderson_exponent": float(dv),
                        "mapping_residual": float(diff),
                    })

    # Plot 1: numerical curves and generic Born lines for one generic k.
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    mu_index = 0
    for name, *_ in specs:
        rows = [r for r in summary_rows if r["model"] == name and abs(r["mu"]-mus[mu_index]) < 1e-12 and r["n_sites"] == lens[-1]]
        line, = ax.plot([r["sigma"] for r in rows], [r["mean_anderson_lyapunov"] for r in rows], marker="o", label=name)
        tr = next(r for r in theory_rows if r["model"] == name and abs(r["mu"]-mus[mu_index]) < 1e-12)
        ax.plot(sigmas, tr["born_coefficient_per_sigma_squared"]*sigmas**2,
                linestyle="--", color=line.get_color(), alpha=0.65)
    ax.set_xlabel("Disorder standard deviation σ")
    ax.set_ylabel("Anderson Lyapunov exponent γ")
    ax.set_title(f"Stage 20: generic-energy weak-disorder test (μ={mus[0]:.4f})")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    figure_path = out/"stage20_born_vs_numerics.png"
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    # Plot 2: fitted versus predicted leading coefficient.
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    for name, *_ in specs:
        rr = [r for r in fit_rows if r["model"] == name]
        line, = ax.plot([r["k_over_pi"] for r in rr], [r["observed_c2"] for r in rr], marker="o", label=name)
        ax.plot([r["k_over_pi"] for r in rr], [r["born_c2"] for r in rr],
                linestyle="--", color=line.get_color(), alpha=0.65)
    ax.set_xlabel("Clean wave number k/π")
    ax.set_ylabel("Fitted leading coefficient c₂")
    ax.set_title("Stage 20: fitted weak-disorder coefficient versus Born prediction")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    coefficient_figure = out/"stage20_weak_disorder_coefficient.png"
    fig.savefig(coefficient_figure, dpi=180)
    plt.close(fig)

    raw_csv=out/"stage20_anderson_ensemble.csv"
    summary_csv=out/"stage20_lyapunov_summary.csv"
    theory_csv=out/"stage20_born_predictions.csv"
    fit_csv=out/"stage20_weak_disorder_fits.csv"
    profile_csv=out/"stage20_profile_audit.csv"
    mapping_csv=out/"stage20_mapping_audit.csv"
    _write_csv(raw_csv, raw_rows); _write_csv(summary_csv, summary_rows)
    _write_csv(theory_csv, theory_rows); _write_csv(fit_csv, fit_rows)
    _write_csv(profile_csv, profile_audit_rows); _write_csv(mapping_csv, mapping_rows)
    audit={
        "stage":20,"status":"completed","model":"real spinless Kitaev chain, mapped to 1D Anderson equation",
        "hopping":t,"pairing":d,"effective_anderson_hopping":j_eff,"clean_majorana_offset":clean_offset,
        "lengths":list(lens),"sigmas":sigmas.tolist(),"seeds":list(seed_values),
        "chemical_potentials":list(mus),"k_over_pi_values":list(k_values),
        "models":[{"name":n,"kind":kind,"rho":rho} for n,kind,rho in specs],
        "counts":{"transfer_samples":len(raw_rows),"summary_rows":len(summary_rows),"born_rows":len(theory_rows),"fit_rows":len(fit_rows),"mapping_rows":len(mapping_rows)},
        "execution":{"numba_acceleration_available":bool(NUMBA_AVAILABLE),"kernel":"numba" if _anderson_projective_numba is not None else "numpy_fallback"},
        "max_abs_mapping_residual":float(max(abs(r["mapping_residual"]) for r in mapping_rows)),
        "formula":"gamma_A = sigma^2 S(2k)/(8 J^2 sin(k)^2) + o(sigma^2)",
        "caveats":[
            "The leading Born expression is used only at generic in-band wave numbers; exact band-centre, band-edge, and low-denominator commensurability anomalies are excluded.",
            "The Born prediction is the leading c2*sigma^2 term; the numerical fit includes a finite-window c4*sigma^4 correction.",
            "The numerical direct-Anderson and Majorana calculations are related by an exact similarity transform and are an implementation audit, not independent physical invariants.",
            "Finite-length ensemble data do not establish a disorder-driven thermodynamic phase boundary or universality class.",
        ],
        "outputs":{"raw_csv":str(raw_csv),"summary_csv":str(summary_csv),"theory_csv":str(theory_csv),"fit_csv":str(fit_csv),"profile_csv":str(profile_csv),"mapping_csv":str(mapping_csv),"figure":str(figure_path),"coefficient_figure":str(coefficient_figure)},
    }
    audit_path=out/"stage20_audit.json"
    audit_path.write_text(json.dumps(audit,indent=2),encoding="utf-8")
    return {"audit":audit,"json":str(audit_path),"raw_csv":str(raw_csv),"summary_csv":str(summary_csv),"theory_csv":str(theory_csv),"fit_csv":str(fit_csv),"profile_csv":str(profile_csv),"mapping_csv":str(mapping_csv),"figure":str(figure_path),"coefficient_figure":str(coefficient_figure)}


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="data/stage20")
    parser.add_argument("--length",type=int,default=16384)
    parser.add_argument("--seeds",type=int,default=64)
    parser.add_argument("--bootstrap",type=int,default=2000)
    args=parser.parse_args()
    result=run_stage20(args.output,lengths=(args.length//4,args.length//2,args.length),
        seeds=tuple(range(4101,4101+args.seeds)),bootstrap_samples=args.bootstrap)
    print(json.dumps(result["audit"],indent=2))
