import tempfile
import unittest

import numpy as np

from qalc_kitaev_invariants import kitaev_majorana_transfer_lyapunov
from stage17_mu_zero_collapse import (
    _batched_prefix_exponents,
    _w_crossing,
    run_stage17,
)


class Stage17MuZeroCollapseTests(unittest.TestCase):
    def test_batched_explicit_qr_matches_scalar_solver(self):
        seeds = (7, 11, 19)
        length = 128
        profiles = np.vstack([np.random.default_rng(s).uniform(-1, 1, length) for s in seeds])
        got = _batched_prefix_exponents(profiles, 2.7, (32, 64, 128))
        for n in (32, 64, 128):
            for i, seed in enumerate(seeds):
                scalar = kitaev_majorana_transfer_lyapunov(
                    chemical_potential=0.0,
                    disorder_amplitude=2.7,
                    seed=seed,
                    iterations=n,
                    disorder_profile=2.7 * profiles[i, :n],
                    zero_tolerance=0.03,
                )
                self.assertAlmostEqual(got[n][i, 0], scalar["largest_lyapunov_exponent"], places=11)
                self.assertAlmostEqual(got[n][i, 1], scalar["smallest_lyapunov_exponent"], places=11)

    def test_mu_zero_clean_chain_is_topological_candidate(self):
        profiles = np.zeros((3, 64))
        got = _batched_prefix_exponents(profiles, 0.0, (16, 64))
        expected = 0.5 * np.log(1.0 / 3.0)
        for n in (16, 64):
            np.testing.assert_allclose(got[n][:, 0], expected, atol=1e-12)
            np.testing.assert_allclose(got[n][:, 1], expected, atol=1e-12)

    def test_w_crossing_handles_interpolation_and_censoring(self):
        root, status, changes = _w_crossing(np.array([1., 2., 3.]), np.array([-1., -0.5, 0.5]))
        self.assertAlmostEqual(root, 2.5)
        self.assertEqual(status, "INTERPOLATED_ZERO_CROSSING")
        self.assertEqual(changes, 1)
        root, status, _ = _w_crossing(np.array([1., 2., 3.]), np.array([0.1, 0.2, 0.3]))
        self.assertEqual(root, 1.0)
        self.assertEqual(status, "NO_RESOLVED_TOPOLOGICAL_WINDOW_IN_SCAN")
        root, status, _ = _w_crossing(np.array([1., 2., 3.]), np.array([-0.3, -0.2, -0.1]))
        self.assertIsNone(root)
        self.assertEqual(status, "CROSSING_BELOW_ZERO_OUTSIDE_SCAN")

    def test_small_clean_run_writes_all_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_stage17(
                tmp,
                lengths=(16, 32),
                disorder_amplitudes=(0.0, 0.5, 1.0),
                seeds=(3, 5, 7),
                bootstrap_samples=500,
                include_threeway_spot_checks=False,
            )
        self.assertEqual(result["summary"]["counts"]["transfer_samples"], 18)
        self.assertEqual(len(result["summary"]["critical_disorder_by_length"]), 2)
        for key in ("transfer_csv", "summary_csv", "critical_disorder_csv", "lyapunov_figure",
                    "critical_disorder_figure", "seed_bank_robustness_csv", "json"):
            self.assertTrue(result[key])

    def test_small_threeway_spot_check_retains_undefined_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_stage17(
                tmp,
                lengths=(16, 32),
                disorder_amplitudes=(0.0, 0.5, 1.0),
                seeds=(3, 5),
                bootstrap_samples=500,
                include_threeway_spot_checks=True,
                crossvalidation_disorders=(0.5,),
                crossvalidation_lengths=(16,),
                crossvalidation_seed_count=2,
            )
        summary = result["summary"]["nearcritical_threeway_spot_check_summary"]
        self.assertEqual(summary["samples"], 2)
        self.assertTrue(result["threeway_spotchecks_csv"])

    def test_invalid_seed_and_length_grids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_stage17(tmp, lengths=(32, 16), disorder_amplitudes=(1., 2.), seeds=(1, 2), bootstrap_samples=500)
            with self.assertRaises(ValueError):
                run_stage17(tmp, lengths=(16,), disorder_amplitudes=(1., 1.), seeds=(1, 2), bootstrap_samples=500)
            with self.assertRaises(ValueError):
                run_stage17(tmp, lengths=(16,), disorder_amplitudes=(1., 2.), seeds=(1, True), bootstrap_samples=500)


if __name__ == "__main__":
    unittest.main()
