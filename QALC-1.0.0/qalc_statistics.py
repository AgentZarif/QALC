"""Statistical summaries for finite-ensemble class-D disorder studies.

This module deliberately separates three outcomes:
  * Bott index +1,
  * Bott index -1,
  * Bott index 0,
  * undefined Bott index.

A nonzero Bott index is counted as nontrivial irrespective of orientation.
Undefined samples are not silently classified as trivial. Confidence intervals
are Wilson score intervals for proportions and percentile bootstrap intervals
for continuous sample statistics. Crossing bootstrap intervals are conditional
on a crossing being present and must not be read as thermodynamic critical-point
confidence intervals.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Iterable, Literal

import numpy as np
from scipy.stats import norm


class StatisticalAnalysisError(ValueError):
    """Raised when an ensemble or statistical request is not well-defined."""


def wilson_interval(
    successes: int, trials: int, *, confidence: float = 0.95,
) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if isinstance(successes, (bool, np.bool_)) or not isinstance(successes, (int, np.integer)):
        raise StatisticalAnalysisError("successes must be an integer")
    if isinstance(trials, (bool, np.bool_)) or not isinstance(trials, (int, np.integer)):
        raise StatisticalAnalysisError("trials must be an integer")
    if trials < 1 or successes < 0 or successes > trials:
        raise StatisticalAnalysisError("require 0 <= successes <= trials and trials >= 1")
    level = float(confidence)
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise StatisticalAnalysisError("confidence must lie strictly between 0 and 1")
    z = float(norm.ppf(0.5 + level / 2.0))
    p = successes / trials
    denom = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denom
    half = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denom
    return max(0.0, min(p, center - half)), min(1.0, max(p, center + half))


def bootstrap_interval(
    values: Iterable[float], *, statistic: Literal["mean", "median"] = "median",
    n_resamples: int = 5000, confidence: float = 0.95, seed: int = 20261129,
) -> dict:
    """Percentile bootstrap interval for a mean or median.

    Resampling is with replacement from the supplied independent realization
    values. This is not a spatial-block bootstrap and does not correct for
    correlations between disorder realizations or across system sizes.
    """
    sample = np.asarray(list(values), dtype=np.float64)
    if sample.ndim != 1 or sample.size < 2 or not np.all(np.isfinite(sample)):
        raise StatisticalAnalysisError("values must contain at least two finite numbers")
    if statistic not in {"mean", "median"}:
        raise StatisticalAnalysisError("statistic must be 'mean' or 'median'")
    if isinstance(n_resamples, bool) or int(n_resamples) < 200:
        raise StatisticalAnalysisError("n_resamples must be an integer >= 200")
    n_resamples = int(n_resamples)
    level = float(confidence)
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise StatisticalAnalysisError("confidence must lie strictly between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise StatisticalAnalysisError("seed must be an integer")
    reducer = np.mean if statistic == "mean" else np.median
    estimate = float(reducer(sample))
    rng = np.random.default_rng(int(seed))
    # Chunking caps temporary allocation for unusually large bootstrap runs.
    draws = np.empty(n_resamples, dtype=np.float64)
    chunk = min(512, n_resamples)
    for start in range(0, n_resamples, chunk):
        count = min(chunk, n_resamples - start)
        indices = rng.integers(0, sample.size, size=(count, sample.size))
        draws[start:start + count] = reducer(sample[indices], axis=1)
    alpha = (1.0 - level) / 2.0
    lower, upper = np.quantile(draws, [alpha, 1.0 - alpha], method="linear")
    return {
        "estimate": estimate,
        "lower": float(lower),
        "upper": float(upper),
        "bootstrap_standard_error": float(np.std(draws, ddof=1)),
        "confidence": level,
        "method": f"percentile bootstrap of {statistic}",
        "sample_count": int(sample.size),
        "resamples": n_resamples,
        "seed": int(seed),
    }


def _record_groups(records: Iterable[dict]) -> dict[tuple[int, float], list[dict]]:
    groups: dict[tuple[int, float], list[dict]] = defaultdict(list)
    for position, record in enumerate(records):
        try:
            size = record["linear_size"]
            disorder = float(record["disorder_amplitude"])
            defined = record["bott_defined"]
            gap = float(record["minimum_positive_energy"])
        except (KeyError, TypeError, ValueError) as exc:
            raise StatisticalAnalysisError(f"record {position} is missing valid required fields") from exc
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
            raise StatisticalAnalysisError(f"record {position} has an invalid linear_size")
        if not math.isfinite(disorder) or disorder < 0 or not math.isfinite(gap) or gap < 0:
            raise StatisticalAnalysisError(f"record {position} has invalid disorder or gap")
        if not isinstance(defined, (bool, np.bool_)):
            # CSV inputs may encode booleans as strings.
            if isinstance(defined, str) and defined.lower() in {"true", "false"}:
                defined = defined.lower() == "true"
                record = dict(record)
                record["bott_defined"] = defined
            else:
                raise StatisticalAnalysisError(f"record {position} has invalid bott_defined")
        if defined:
            index = record.get("bott_index")
            if isinstance(index, str):
                try:
                    index = int(index)
                except ValueError as exc:
                    raise StatisticalAnalysisError(f"record {position} has invalid bott_index") from exc
            if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
                raise StatisticalAnalysisError(f"defined record {position} requires an integer bott_index")
            record = dict(record)
            record["bott_index"] = int(index)
        else:
            record = dict(record)
        record["linear_size"] = int(size)
        record["disorder_amplitude"] = disorder
        record["bott_defined"] = bool(defined)
        record["minimum_positive_energy"] = gap
        groups[(int(size), disorder)].append(record)
    if not groups:
        raise StatisticalAnalysisError("records must not be empty")
    return groups


def summarize_class_d_ensembles(
    records: Iterable[dict], *, n_resamples: int = 3000,
    confidence: float = 0.95, seed: int = 20261129,
) -> dict:
    """Summarize Bott outcomes and gap uncertainty for each (L,W) ensemble.

    A nontrivial realization means ``Bott != 0`` and includes either sign.
    Undefined Bott results are reported separately and excluded from conditional
    nontrivial fractions. The attempted-sample fraction is also included, with
    undefined outcomes not counted as verified nontrivial samples.
    """
    groups = _record_groups(records)
    summaries = []
    for group_number, ((size, disorder), rows) in enumerate(sorted(groups.items())):
        defined_rows = [row for row in rows if row["bott_defined"]]
        indices = [int(row["bott_index"]) for row in defined_rows]
        total = len(rows)
        n_defined = len(defined_rows)
        counts = {
            "minus_one": sum(value == -1 for value in indices),
            "zero": sum(value == 0 for value in indices),
            "plus_one": sum(value == 1 for value in indices),
            "other_nonzero": sum(value not in {-1, 0, 1} for value in indices),
        }
        n_nontrivial = sum(value != 0 for value in indices)
        n_positive = sum(value > 0 for value in indices)
        n_negative = sum(value < 0 for value in indices)
        n_undefined = total - n_defined
        gaps = [float(row["minimum_positive_energy"]) for row in rows]
        gap_ci = bootstrap_interval(
            gaps, statistic="median", n_resamples=n_resamples, confidence=confidence,
            seed=int(seed) + group_number,
        ) if len(gaps) >= 2 else None
        defined_ci = wilson_interval(n_defined, total, confidence=confidence)
        nontrivial_ci = wilson_interval(n_nontrivial, n_defined, confidence=confidence) if n_defined else None
        positive_ci = wilson_interval(n_positive, n_defined, confidence=confidence) if n_defined else None
        negative_ci = wilson_interval(n_negative, n_defined, confidence=confidence) if n_defined else None
        summaries.append({
            "linear_size": size,
            "disorder_amplitude": disorder,
            "sample_count": total,
            "defined_count": n_defined,
            "undefined_count": n_undefined,
            "defined_fraction": n_defined / total,
            "defined_fraction_wilson_ci": list(defined_ci),
            "bott_index_counts": counts,
            "nontrivial_count": n_nontrivial,
            "nontrivial_fraction_conditional_on_defined": (n_nontrivial / n_defined) if n_defined else None,
            "nontrivial_fraction_wilson_ci": list(nontrivial_ci) if nontrivial_ci else None,
            "positive_fraction_conditional_on_defined": (n_positive / n_defined) if n_defined else None,
            "positive_fraction_wilson_ci": list(positive_ci) if positive_ci else None,
            "negative_fraction_conditional_on_defined": (n_negative / n_defined) if n_defined else None,
            "negative_fraction_wilson_ci": list(negative_ci) if negative_ci else None,
            "verified_nontrivial_fraction_of_all_attempts": n_nontrivial / total,
            "median_minimum_positive_energy": gap_ci["estimate"] if gap_ci else None,
            "median_minimum_positive_energy_bootstrap_ci": [gap_ci["lower"], gap_ci["upper"]] if gap_ci else None,
            "gap_bootstrap": gap_ci,
        })
    return {
        "summaries": summaries,
        "classification_rule": "nontrivial iff defined Bott index != 0; +/- signs are retained separately",
        "undefined_rule": "undefined Bott outcomes are reported separately, not silently classified as trivial",
        "proportion_interval": "Wilson score interval",
        "gap_interval": "percentile bootstrap over independent realization-level gaps",
        "scope": "finite-ensemble uncertainty summaries; not thermodynamic critical-point inference",
    }


def _crossing_value(w_low: float, w_high: float, difference_low: float, difference_high: float) -> float | None:
    if not (math.isfinite(difference_low) and math.isfinite(difference_high)):
        return None
    scale = max(1.0, abs(difference_low), abs(difference_high))
    eps = 1.0e-12 * scale
    if abs(difference_low) <= eps and abs(difference_high) <= eps:
        return None  # indistinguishable curves throughout this bracket
    if difference_low * difference_high > 0:
        return None
    if abs(difference_high - difference_low) <= eps:
        return None
    return float(w_low - difference_low * (w_high - w_low) / (difference_high - difference_low))


def bootstrap_pairwise_size_crossing(
    records: Iterable[dict], *, size_a: int, size_b: int,
    disorder_low: float, disorder_high: float, n_resamples: int = 4000,
    confidence: float = 0.95, seed: int = 314159,
) -> dict:
    """Cluster-bootstrap an interpolated crossing of nontrivial fractions.

    The same seed indices are resampled for both sizes and both disorder values,
    preserving the matched-seed design. The reported percentile interval is
    conditional on a crossing being observed in that bootstrap replicate; the
    separate crossing-detection fraction is essential to interpretation.
    """
    groups = _record_groups(records)
    la, lb = int(size_a), int(size_b)
    wl, wh = float(disorder_low), float(disorder_high)
    if la == lb or min(la, lb) < 1 or not (math.isfinite(wl) and math.isfinite(wh) and wl < wh):
        raise StatisticalAnalysisError("sizes must differ and disorder bracket must be finite and increasing")
    required = ((la, wl), (la, wh), (lb, wl), (lb, wh))
    if any(key not in groups for key in required):
        raise StatisticalAnalysisError("records must contain both sizes at both disorder bracket endpoints")
    maps = {}
    for key in required:
        mapping = {}
        for row in groups[key]:
            if "seed" not in row or row["seed"] is None:
                raise StatisticalAnalysisError("crossing bootstrap requires integer realization seeds")
            seed_value = int(row["seed"])
            if seed_value in mapping:
                raise StatisticalAnalysisError("duplicate seed within a size/disorder group")
            mapping[seed_value] = row
        maps[key] = mapping
    common = sorted(set.intersection(*(set(maps[key]) for key in required)))
    if len(common) < 2:
        raise StatisticalAnalysisError("at least two matched seeds are required across all four groups")
    if isinstance(n_resamples, bool) or int(n_resamples) < 200:
        raise StatisticalAnalysisError("n_resamples must be an integer >= 200")
    level = float(confidence)
    if not math.isfinite(level) or not 0 < level < 1:
        raise StatisticalAnalysisError("confidence must lie strictly between 0 and 1")
    rng = np.random.default_rng(int(seed))

    def fraction(size: int, disorder: float, sampled_seeds: np.ndarray) -> float | None:
        selected = [maps[(size, disorder)][int(s)] for s in sampled_seeds]
        valid = [row for row in selected if row["bott_defined"]]
        if not valid:
            return None
        return sum(int(row["bott_index"]) != 0 for row in valid) / len(valid)

    def observed_fraction(size: int, disorder: float) -> float | None:
        rows = [row for row in groups[(size, disorder)] if row["bott_defined"]]
        if not rows:
            return None
        return sum(int(row["bott_index"]) != 0 for row in rows) / len(rows)

    observed_a_low = observed_fraction(la, wl)
    observed_b_low = observed_fraction(lb, wl)
    observed_a_high = observed_fraction(la, wh)
    observed_b_high = observed_fraction(lb, wh)
    observed = None
    if None not in (observed_a_low, observed_b_low, observed_a_high, observed_b_high):
        observed = _crossing_value(wl, wh, observed_a_low - observed_b_low, observed_a_high - observed_b_high)

    boot = []
    for _ in range(int(n_resamples)):
        sampled = rng.choice(common, size=len(common), replace=True)
        values = [fraction(size, disorder, sampled) for size, disorder in required]
        if any(value is None for value in values):
            continue
        # Order required: a-low, a-high, b-low, b-high.
        da = values[0] - values[2]
        db = values[1] - values[3]
        crossing = _crossing_value(wl, wh, da, db)
        if crossing is not None:
            boot.append(crossing)
    crossing_fraction = len(boot) / int(n_resamples)
    crossing_ci = wilson_interval(len(boot), int(n_resamples), confidence=level)
    if boot:
        alpha = (1.0 - level) / 2.0
        ci = np.quantile(np.asarray(boot), [alpha, 1.0 - alpha], method="linear")
        median = float(np.median(boot))
    else:
        ci = (None, None)
        median = None
    return {
        "size_a": la,
        "size_b": lb,
        "disorder_bracket": [wl, wh],
        "observed_linear_crossing": observed,
        "bootstrap_crossing_median_conditional": median,
        "bootstrap_crossing_percentile_ci_conditional": [float(ci[0]), float(ci[1])] if boot else None,
        "bootstrap_replicates": int(n_resamples),
        "replicates_with_crossing": len(boot),
        "crossing_detection_fraction": crossing_fraction,
        "crossing_detection_wilson_ci": list(crossing_ci),
        "matched_seed_count": len(common),
        "method": "matched-seed cluster bootstrap; linear interpolation between bracket endpoints",
        "scope_warning": "conditional finite-size curve crossing only; not a thermodynamic critical point or exponent estimate",
    }


def analyze_class_d_ensembles(
    records: Iterable[dict], *, n_resamples: int = 3000,
    crossing_bracket: tuple[float, float] | None = (3.5, 4.0),
    confidence: float = 0.95, seed: int = 20261129,
) -> dict:
    """Combined finite-ensemble summaries and adjacent-size crossing checks."""
    materialized = list(records)
    summary = summarize_class_d_ensembles(
        materialized, n_resamples=n_resamples, confidence=confidence, seed=seed,
    )
    crossings = []
    if crossing_bracket is not None:
        groups = _record_groups(materialized)
        sizes = sorted({key[0] for key in groups})
        for size_a, size_b in zip(sizes[:-1], sizes[1:]):
            wl, wh = crossing_bracket
            if all(key in groups for key in ((size_a, float(wl)), (size_a, float(wh)), (size_b, float(wl)), (size_b, float(wh)))):
                crossings.append(bootstrap_pairwise_size_crossing(
                    materialized, size_a=size_a, size_b=size_b,
                    disorder_low=float(wl), disorder_high=float(wh),
                    n_resamples=max(500, n_resamples), confidence=confidence,
                    seed=seed + 1009 * size_a + 9176 * size_b,
                ))
    return {
        **summary,
        "adjacent_size_crossings": crossings,
        "crossing_warning": "crossing estimates are exploratory finite-size diagnostics; no unique thermodynamic critical point is inferred",
    }
