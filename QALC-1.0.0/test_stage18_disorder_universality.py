import tempfile
import unittest

import numpy as np

from qalc_kitaev_invariants import kitaev_majorana_transfer_lyapunov
from stage18_disorder_universality import (
    _batched_profile_prefix_exponents,
    _crossing,
    _standardized_profiles,
    run_stage18,
)


class Stage18DisorderUniversalityTests(unittest.TestCase):
    def test_profile_families_have_unit_theoretical_variance_and_target_correlation(self):
        seeds = tuple(range(20))
        length = 4000
        box = _standardized_profiles(seeds, length, "box_iid", None, 0)
        normal = _standardized_profiles(seeds, length, "gaussian_iid", None, 1)
        ar = _standardized_profiles(seeds, length, "gaussian_ar1", 0.6, 2)
        self.assertLess(abs(float(np.var(box)) - 1.0), 0.04)
        self.assertLess(abs(float(np.var(normal)) - 1.0), 0.04)
        self.assertLess(abs(float(np.var(ar)) - 1.0), 0.06)
        empirical = np.mean([np.corrcoef(row[:-1], row[1:])[0, 1] for row in ar])
        self.assertAlmostEqual(float(empirical), 0.6, delta=0.04)

    def test_batched_actual_profiles_match_scalar_recurrence(self):
        seeds = (5, 17, 29)
        length = 128
        profiles = np.vstack([
            1.9 * _standardized_profiles((seed,), length, "gaussian_ar1", 0.5, 3)[0]
            for seed in seeds
        ])
        result = _batched_profile_prefix_exponents(profiles, (32, 64, 128))
        for n in (32, 64, 128):
            for row in range(len(seeds)):
                profile = profiles[row, :n]
                amp = float(np.max(np.abs(profile))) + 1e-9
                scalar = kitaev_majorana_transfer_lyapunov(
                    chemical_potential=0.0, disorder_amplitude=amp,
                    seed=seeds[row], iterations=n, disorder_profile=profile,
                )
                self.assertAlmostEqual(result[n][row, 0], scalar["largest_lyapunov_exponent"], places=11)
                self.assertAlmostEqual(result[n][row, 1], scalar["smallest_lyapunov_exponent"], places=11)

    def test_crossing_statuses_are_explicit(self):
        root, status, nchanges = _crossing(np.array([1., 2., 3.]), np.array([-1., -0.5, 0.5]))
        self.assertAlmostEqual(root, 2.5)
        self.assertEqual(status, "INTERPOLATED_ZERO_CROSSING")
        self.assertEqual(nchanges, 1)
        root, status, _ = _crossing(np.array([1., 2., 3.]), np.array([0.1, 0.2, 0.3]))
        self.assertIsNone(root)
        self.assertEqual(status, "NO_RESOLVED_TOPOLOGICAL_WINDOW_IN_SCAN")
        root, status, _ = _crossing(np.array([1., 2., 3.]), np.array([-0.3, -0.2, -0.1]))
        self.assertIsNone(root)
        self.assertEqual(status, "CROSSING_ABOVE_SCAN")

    def test_small_run_writes_reproducible_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_stage18(
                tmp, lengths=(16, 32), disorder_standard_deviations=(1.0, 1.5, 2.0, 2.5),
                seeds=tuple(range(8)), correlations=(0.5,), bootstrap_samples=500,
                include_threeway_spot_checks=False,
            )
        self.assertEqual(result["summary"]["counts"]["transfer_samples"], 2 * 3 * 4 * 8)
        self.assertEqual(result["summary"]["counts"]["critical_rows"], 3 * 2)
        self.assertEqual(result["summary"]["counts"]["paired_comparison_rows"], 3 * 2)
        for key in ("transfer_csv", "summary_csv", "critical_csv", "profile_audit_csv",
                    "paired_comparisons_csv", "seed_bank_csv", "lyapunov_figure", "critical_figure", "json"):
            self.assertTrue(result[key])

    def test_small_run_is_reproducible_for_seeded_ensembles(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            kwargs = dict(
                lengths=(16, 32), disorder_standard_deviations=(1.0, 1.5, 2.0, 2.5),
                seeds=tuple(range(8)), correlations=(0.5,), bootstrap_samples=500,
                include_threeway_spot_checks=False, bootstrap_seed=9876,
            )
            a = run_stage18(first, **kwargs)
            b = run_stage18(second, **kwargs)
            with open(a["critical_csv"], encoding="utf-8") as fa:
                text_a = fa.read()
            with open(b["critical_csv"], encoding="utf-8") as fb:
                text_b = fb.read()
            self.assertEqual(text_a, text_b)
            with open(a["transfer_csv"], encoding="utf-8") as fa:
                raw_a = fa.read()
            with open(b["transfer_csv"], encoding="utf-8") as fb:
                raw_b = fb.read()
            self.assertEqual(raw_a, raw_b)

    def test_small_run_threeway_retains_undefineds(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_stage18(
                tmp, lengths=(16, 32), disorder_standard_deviations=(0.5, 1.0, 1.5, 2.0),
                seeds=tuple(range(8)), correlations=(0.5,), bootstrap_samples=500,
                include_threeway_spot_checks=True, spotcheck_lengths=(8, 16), spotcheck_seed_count=2,
            )
        self.assertEqual(result["summary"]["threeway_spotcheck_summary"]["samples"], 3 * 2 * 2)
        self.assertTrue(result["threeway_csv"])

    def test_invalid_grids_and_seeds_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_stage18(tmp, lengths=(32, 16), seeds=tuple(range(8)), bootstrap_samples=500)
            with self.assertRaises(ValueError):
                run_stage18(tmp, lengths=(16,), disorder_standard_deviations=(1., 1.), seeds=tuple(range(8)), bootstrap_samples=500)
            with self.assertRaises(ValueError):
                run_stage18(tmp, lengths=(16,), seeds=(1, 2, 3, 4, 5, 6, 7, True), bootstrap_samples=500)
            with self.assertRaises(ValueError):
                run_stage18(tmp, lengths=(16,), seeds=tuple(range(8)), correlations=(1.0,), bootstrap_samples=500)


if __name__ == "__main__":
    unittest.main()
