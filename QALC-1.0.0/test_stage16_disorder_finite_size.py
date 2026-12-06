import tempfile
import unittest

from stage16_disorder_finite_size import _crossing, run_stage16


class Stage16FiniteSizeTests(unittest.TestCase):
    def test_crossing_interpolates_and_reports_missing_window(self):
        root, status = _crossing([0.0, 1.0, 2.0], [-1.0, -0.5, 0.5])
        self.assertAlmostEqual(root, 1.5)
        self.assertEqual(status, "INTERPOLATED_ZERO_CROSSING")
        root, status = _crossing([0.0, 1.0, 2.0], [0.1, 0.2, 0.3])
        self.assertEqual(root, 0.0)
        self.assertEqual(status, "NO_RESOLVED_TOPOLOGICAL_WINDOW")
        root, status = _crossing([0.0, 1.0, 2.0], [-1.0, -0.5, -0.1])
        self.assertIsNone(root)
        self.assertEqual(status, "CROSSING_ABOVE_MU_GRID")

    def test_small_clean_ensemble_has_expected_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_stage16(
                tmp,
                lengths=(16, 24),
                chemical_potentials=(0.0, 1.0, 2.0, 3.0),
                disorder_amplitudes=(0.0,),
                seeds=(7, 11),
                bootstrap_samples=200,
                include_crossvalidation=False,
            )
        summary = result["summary"]
        self.assertEqual(summary["counts"]["transfer_samples"], 16)
        rows = summary["critical_mu_by_disorder_and_length"]["0.0"]
        for row in rows:
            self.assertIsNotNone(row["positive_mu_critical_estimate"])
            self.assertAlmostEqual(row["positive_mu_critical_estimate"], 2.0, delta=0.2)
            self.assertAlmostEqual(row["bootstrap_fraction_with_resolved_positive_mu_crossing"], 1.0)

    def test_small_matched_threeway_spot_check_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_stage16(
                tmp,
                lengths=(16, 24),
                chemical_potentials=(0.0, 1.0, 2.0, 3.0),
                disorder_amplitudes=(0.0,),
                seeds=(7, 11),
                bootstrap_samples=200,
                include_crossvalidation=True,
                crossvalidation_disorders=(0.0,),
                crossvalidation_seed_count=2,
                crossvalidation_lengths=(16,),
            )
        self.assertEqual(result["summary"]["counts"]["crossvalidation_samples"], 4)
        self.assertTrue(result["crossvalidation_csv"])

    def test_bootstrap_requires_at_least_200_resamples(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_stage16(tmp, lengths=(16,), chemical_potentials=(0.0, 1.0),
                            disorder_amplitudes=(0.0,), seeds=(1, 2), bootstrap_samples=50,
                            include_crossvalidation=False)


if __name__ == "__main__":
    unittest.main()
