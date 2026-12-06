#!/usr/bin/env python3
"""Independent audit of the preserved QALC Stage 20 data.

Uses only Python's standard library and NumPy. It independently regenerates
selected disorder profiles, evaluates an explicit Anderson transfer-matrix
product with batched QR, and independently refits the 21 weak-disorder
coefficients with a seed-level percentile bootstrap.

Run from the repository root:
    python audit/independent_stage20_audit.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stage20"
MODELS = (
    ("box_iid", "box_iid", None),
    ("gaussian_iid", "gaussian_iid", None),
    ("binary_iid", "binary_iid", None),
    ("gaussian_ar1_rho_p0p5", "gaussian_ar1", 0.5),
    ("gaussian_ar1_rho_p0p8", "gaussian_ar1", 0.8),
    ("gaussian_ar1_rho_m0p5", "gaussian_ar1", -0.5),
    ("gaussian_ar1_rho_m0p8", "gaussian_ar1", -0.8),
)
SEEDS = tuple(range(4101, 4109))  # independent numerical reproduction subset
LENGTHS = (4096, 8192, 16384)
SIGMAS = np.asarray((0.025, 0.04, 0.055, 0.07, 0.085, 0.10, 0.12, 0.14))
K_VALUES = (0.655, 0.677, 0.760)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_profile(seed: int, n: int, kind: str, rho: float | None, model_index: int) -> np.ndarray:
    """Independent reimplementation of the documented seeded ensembles."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(model_index), 1909]))
    if kind == "box_iid":
        return rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), size=n)
    if kind == "gaussian_iid":
        return rng.normal(0.0, 1.0, size=n)
    if kind == "binary_iid":
        return rng.choice(np.asarray([-1.0, 1.0]), size=n)
    if kind == "gaussian_ar1":
        if rho is None:
            raise ValueError("AR(1) model requires rho")
        innovations = rng.normal(0.0, 1.0, size=n)
        profile = np.empty(n, dtype=np.float64)
        profile[0] = rng.normal()
        scale = math.sqrt(1.0 - rho * rho)
        for j in range(1, n):
            profile[j] = rho * profile[j - 1] + scale * innovations[j]
        return profile
    raise ValueError(f"unknown model kind: {kind}")


def independent_qr_profiles(base: np.ndarray, mu: float, j_eff: float) -> dict[int, np.ndarray]:
    """Explicit Anderson transfer matrices; no QALC propagation helper used."""
    count = len(SIGMAS) * len(SEEDS)
    potentials = (SIGMAS[:, None, None] * base[None, :, :]).reshape(count, -1)
    qmat = np.broadcast_to(np.eye(2), (count, 2, 2)).copy()
    logs = np.zeros((count, 2), dtype=np.float64)
    snapshots: dict[int, np.ndarray] = {}
    for site in range(LENGTHS[-1]):
        step = np.zeros((count, 2, 2), dtype=np.float64)
        step[:, 0, 0] = (potentials[:, site] - mu) / j_eff
        step[:, 0, 1] = -1.0
        step[:, 1, 0] = 1.0
        qmat, rmat = np.linalg.qr(step @ qmat)
        diag = np.abs(np.diagonal(rmat, axis1=1, axis2=2))
        if np.any(diag <= np.finfo(float).tiny) or np.any(~np.isfinite(diag)):
            raise ArithmeticError("independent QR product became singular")
        logs += np.log(diag)
        n = site + 1
        if n in LENGTHS:
            snapshots[n] = (logs[:, 0] / n).reshape(len(SIGMAS), len(SEEDS)).copy()
    return snapshots


def independent_bootstrap(raw_rows: list[dict[str, str]], fit_rows: list[dict[str, str]]) -> dict:
    """Recompute c2,c4 fits and seed-bootstrap intervals for all 21 cases."""
    grouped: dict[tuple[str, float], list[dict[str, str]]] = {}
    for row in raw_rows:
        if int(row["n_sites"]) == 16384:
            key = (row["model"], float(row["k_over_pi"]))
            grouped.setdefault(key, []).append(row)
    fit_lookup = {(r["model"], float(r["k_over_pi"])): r for r in fit_rows}
    rng = np.random.default_rng(20261130)
    bootstrap_indices = rng.integers(0, 64, size=(2000, 64))
    comparisons = []
    for key, records in sorted(grouped.items()):
        sigma_values = sorted({float(r["sigma"]) for r in records})
        seed_values = sorted({int(r["seed"]) for r in records})
        if len(sigma_values) != 8 or len(seed_values) != 64:
            raise AssertionError(f"unexpected fit grid for {key}")
        lookup = {(float(r["sigma"]), int(r["seed"])): float(r["anderson_lyapunov"]) for r in records}
        y = np.asarray([[lookup[(s, seed)] for seed in seed_values] for s in sigma_values])
        use = np.asarray(sigma_values) <= 0.12
        x2 = np.asarray(sigma_values)[use] ** 2
        design = np.column_stack((x2, x2 * x2))
        yfit = y[use, :]
        coefficients = np.linalg.lstsq(design, yfit, rcond=None)[0]
        boot_c2 = np.empty(2000)
        for b, indices in enumerate(bootstrap_indices):
            seed_mean = np.mean(yfit[:, indices], axis=1)
            boot_c2[b] = np.linalg.lstsq(design, seed_mean, rcond=None)[0][0]
        source = fit_lookup[key]
        born = float(source["born_c2"])
        low, high = np.quantile(boot_c2, (0.025, 0.975))
        comparisons.append({
            "model": key[0], "k_over_pi": key[1],
            "c2_abs_difference": abs(float(np.mean(coefficients[0])) - float(source["observed_c2"])),
            "bootstrap_low_abs_difference": abs(float(low) - float(source["observed_c2_bootstrap_low95"])),
            "bootstrap_high_abs_difference": abs(float(high) - float(source["observed_c2_bootstrap_high95"])),
            "born_c2": born, "bootstrap_low": float(low), "bootstrap_high": float(high),
            "born_inside_interval": bool(low <= born <= high),
        })
    return {
        "comparison_count": len(comparisons),
        "born_inside_seed_bootstrap_95_interval": sum(x["born_inside_interval"] for x in comparisons),
        "comparisons": comparisons,
        "max_c2_abs_difference": max(x["c2_abs_difference"] for x in comparisons),
        "max_bootstrap_bound_abs_difference": max(
            max(x["bootstrap_low_abs_difference"], x["bootstrap_high_abs_difference"])
            for x in comparisons
        ),
    }


def main() -> None:
    raw_path = DATA / "stage20_anderson_ensemble.csv"
    fit_path = DATA / "stage20_weak_disorder_fits.csv"
    raw = read_csv(raw_path)
    fit = read_csv(fit_path)
    keys = [(r["model"], float(r["k_over_pi"]), float(r["sigma"]), int(r["n_sites"]), int(r["seed"])) for r in raw]
    duplicate_count = len(keys) - len(set(keys))
    if duplicate_count:
        raise AssertionError(f"found {duplicate_count} duplicate raw sample keys")
    if len(raw) != 32256:
        raise AssertionError(f"expected 32256 rows, got {len(raw)}")
    original = {(
        r["model"], float(r["k_over_pi"]), float(r["sigma"]), int(r["n_sites"]), int(r["seed"])
    ): float(r["anderson_lyapunov"]) for r in raw}

    reproduced = 0
    maximum_difference = 0.0
    t, delta = 1.0, 0.5
    j_eff = math.sqrt(t * t - delta * delta)
    for model_index, (name, kind, rho) in enumerate(MODELS):
        base = np.vstack([make_profile(seed, LENGTHS[-1], kind, rho, model_index) for seed in SEEDS])
        for k_over_pi in K_VALUES:
            mu = -2.0 * j_eff * math.cos(math.pi * k_over_pi)
            snapshots = independent_qr_profiles(base, mu, j_eff)
            for n in LENGTHS:
                values = snapshots[n]
                for si, sigma in enumerate(SIGMAS):
                    for sj, seed in enumerate(SEEDS):
                        key = (name, k_over_pi, float(sigma), n, seed)
                        diff = abs(values[si, sj] - original[key])
                        maximum_difference = max(maximum_difference, diff)
                        reproduced += 1
    bootstrap = independent_bootstrap(raw, fit)
    report = {
        "raw_rows": len(raw),
        "unique_sample_keys": len(set(keys)),
        "duplicate_sample_keys": duplicate_count,
        "independent_qr_reproduced_rows": reproduced,
        "independent_qr_max_abs_difference": maximum_difference,
        "bootstrap": bootstrap,
        "interpretation": (
            "The 20/21 interval-containment count is descriptive across 21 separate comparisons. "
            "It is not a 95% global coverage guarantee, a p-value, or a multiple-comparison-adjusted test. "
            "Bootstrap intervals quantify seed variability conditional on the chosen finite length, fit window, "
            "and model; they do not include finite-size bias or asymptotic-model error."
        ),
    }
    out = ROOT / "audit" / "stage20_independent_audit_results.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "raw_rows": len(raw),
        "independently_reproduced_rows": reproduced,
        "max_qr_difference": maximum_difference,
        "born_inside_bootstrap_interval": f"{bootstrap['born_inside_seed_bootstrap_95_interval']}/{bootstrap['comparison_count']}",
        "max_bootstrap_bound_difference": bootstrap["max_bootstrap_bound_abs_difference"],
        "report": str(out.relative_to(ROOT)),
    }, indent=2))


if __name__ == "__main__":
    main()
