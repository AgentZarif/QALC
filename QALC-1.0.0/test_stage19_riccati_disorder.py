import tempfile
import unittest

import numpy as np

from stage18_disorder_universality import _batched_profile_prefix_exponents
from stage19_riccati_disorder import (
    _batched_riccati_prefix_exponents,
    _standardized_profiles,
    run_stage19,
)


class Stage19RiccatiDisorderTests(unittest.TestCase):
    def test_binary_and_signed_ar1_profiles_have_expected_statistics(self):
        seeds = tuple(range(40))
        length = 5000
        binary = _standardized_profiles(seeds, length, "binary_iid", None, 2)
        self.assertTrue(np.all(np.isin(binary, (-1.0, 1.0))))
        self.assertAlmostEqual(float(np.mean(binary ** 2)), 1.0, delta=0.0)
        for model_index, rho in ((3, 0.5), (4, 0.8), (5, -0.5), (6, -0.8)):
            profiles = _standardized_profiles(seeds, length, "gaussian_ar1", rho, model_index)
            self.assertAlmostEqual(float(np.mean(np.var(profiles, axis=1))), 1.0, delta=0.06)
            empirical = np.mean([np.corrcoef(row[:-1], row[1:])[0, 1] for row in profiles])
            self.assertAlmostEqual(float(empirical), rho, delta=0.025)

    def test_batched_riccati_matches_batched_qr(self):
        seeds = tuple(range(5))
        base = _standardized_profiles(seeds, 128, "gaussian_ar1", -0.6, 5)
        profiles = np.vstack((0.7 * base, 1.4 * base, 2.1 * base))
        lengths = (32, 64, 128)
        qr = _batched_profile_prefix_exponents(profiles, lengths)
        riccati = _batched_riccati_prefix_exponents(profiles, lengths)
        for n in lengths:
            np.testing.assert_allclose(qr[n][:, 0], riccati[n], rtol=0.0, atol=2e-13)

    def test_small_stage19_run_writes_all_expected_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_stage19(
                tmp,
                lengths=(64, 128),
                disorder_standard_deviations=(1.0, 1.5, 2.0, 2.5),
                seeds=tuple(range(8)),
                bootstrap_samples=500,
                bootstrap_seed=99,
            )
        self.assertEqual(result["summary"]["counts"]["transfer_samples"], 7 * 4 * 8 * 2)
        self.assertLess(result["summary"]["counts"]["max_abs_qr_riccati_difference"], 2e-13)
        for key in ("raw_csv", "summary_csv", "crossing_csv", "profile_audit_csv", "comparison_csv", "exponent_figure", "crossing_figure", "json"):
            self.assertTrue(result[key])


if __name__ == "__main__":
    unittest.main()
