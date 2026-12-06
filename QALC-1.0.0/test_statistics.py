"""Tests for statistical uncertainty and finite-size crossing diagnostics."""
from __future__ import annotations
import unittest

from qalc_statistics import (
    StatisticalAnalysisError,
    analyze_class_d_ensembles,
    bootstrap_interval,
    bootstrap_pairwise_size_crossing,
    summarize_class_d_ensembles,
    wilson_interval,
)


class WilsonIntervalTests(unittest.TestCase):
    def test_zero_and_all_success_intervals_are_bounded(self):
        lo0, hi0 = wilson_interval(0, 10)
        lo1, hi1 = wilson_interval(10, 10)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)
        self.assertLess(lo1, 1.0)
        self.assertAlmostEqual(hi1, 1.0)

    def test_interval_is_symmetric_for_half_successes(self):
        low, high = wilson_interval(5, 10)
        self.assertAlmostEqual((low + high) / 2.0, 0.5, places=12)

    def test_rejects_invalid_inputs(self):
        for args in ((-1, 10), (11, 10), (0, 0), (1.5, 3), (True, 4)):
            with self.subTest(args=args), self.assertRaises(StatisticalAnalysisError):
                wilson_interval(*args)


class BootstrapTests(unittest.TestCase):
    def test_bootstrap_is_reproducible_and_contains_sample_median(self):
        values = [1, 2, 2, 3, 5, 8]
        first = bootstrap_interval(values, seed=1234, n_resamples=1000)
        second = bootstrap_interval(values, seed=1234, n_resamples=1000)
        self.assertEqual(first, second)
        self.assertEqual(first["estimate"], 2.5)
        self.assertLessEqual(first["lower"], first["upper"])

    def test_constant_sample_has_degenerate_interval(self):
        result = bootstrap_interval([3.0] * 5, statistic="mean", n_resamples=500)
        self.assertEqual(result["lower"], 3.0)
        self.assertEqual(result["upper"], 3.0)

    def test_rejects_nonfinite_or_too_short_sample(self):
        with self.assertRaises(StatisticalAnalysisError):
            bootstrap_interval([1.0])
        with self.assertRaises(StatisticalAnalysisError):
            bootstrap_interval([1.0, float("nan")])


def _synthetic_records():
    rows = []
    # Four matched disorder realizations at each size and disorder value.
    # Nontrivial fractions: L=4 goes 2/4 -> 1/4; L=6 goes 1/4 -> 3/4.
    outcomes = {
        (4, 1.0): [1, 1, 0, 0],
        (4, 2.0): [1, 0, 0, 0],
        (6, 1.0): [1, 0, 0, 0],
        (6, 2.0): [1, 1, 1, 0],
    }
    for (size, disorder), values in outcomes.items():
        for seed, index in enumerate(values, start=10):
            rows.append({
                "linear_size": size,
                "disorder_amplitude": disorder,
                "seed": seed,
                "bott_defined": True,
                "bott_index": index,
                "minimum_positive_energy": 0.1 + 0.01 * seed,
            })
    # A negative Bott value is nontrivial; an undefined run stays separate.
    rows[0]["bott_index"] = -1
    rows[-1]["bott_defined"] = False
    rows[-1]["bott_index"] = None
    return rows


class EnsembleSummaryTests(unittest.TestCase):
    def test_nontrivial_counts_include_both_signs_and_keep_undefined_separate(self):
        rows = _synthetic_records()
        result = summarize_class_d_ensembles(rows, n_resamples=500)
        summary = next(item for item in result["summaries"] if item["linear_size"] == 4 and item["disorder_amplitude"] == 1.0)
        self.assertEqual(summary["bott_index_counts"]["minus_one"], 1)
        self.assertEqual(summary["nontrivial_count"], 2)
        self.assertAlmostEqual(summary["nontrivial_fraction_conditional_on_defined"], 0.5)
        self.assertEqual(summary["undefined_count"], 0)
        undefined_summary = next(item for item in result["summaries"] if item["linear_size"] == 6 and item["disorder_amplitude"] == 2.0)
        self.assertEqual(undefined_summary["undefined_count"], 1)
        self.assertEqual(undefined_summary["defined_count"], 3)

    def test_summary_has_wilson_and_bootstrap_uncertainty(self):
        result = summarize_class_d_ensembles(_synthetic_records(), n_resamples=500)
        first = result["summaries"][0]
        self.assertEqual(len(first["nontrivial_fraction_wilson_ci"]), 2)
        self.assertEqual(len(first["median_minimum_positive_energy_bootstrap_ci"]), 2)

    def test_pairwise_matched_seed_crossing(self):
        result = bootstrap_pairwise_size_crossing(
            _synthetic_records(), size_a=4, size_b=6,
            disorder_low=1.0, disorder_high=2.0,
            n_resamples=1000, seed=77,
        )
        self.assertAlmostEqual(result["observed_linear_crossing"], 1.25)
        self.assertGreaterEqual(result["crossing_detection_fraction"], 0.0)
        self.assertLessEqual(result["crossing_detection_fraction"], 1.0)
        self.assertIn("not a thermodynamic", result["scope_warning"])

    def test_combined_analysis_reports_adjacent_size_crossing(self):
        result = analyze_class_d_ensembles(_synthetic_records(), n_resamples=500, crossing_bracket=(1.0, 2.0))
        self.assertEqual(len(result["adjacent_size_crossings"]), 1)

    def test_rejects_duplicate_seed_and_missing_groups(self):
        rows = _synthetic_records()
        duplicate = rows + [dict(rows[0])]
        with self.assertRaises(StatisticalAnalysisError):
            bootstrap_pairwise_size_crossing(duplicate, size_a=4, size_b=6, disorder_low=1.0, disorder_high=2.0)
        with self.assertRaises(StatisticalAnalysisError):
            bootstrap_pairwise_size_crossing(rows[:3], size_a=4, size_b=6, disorder_low=1.0, disorder_high=2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
