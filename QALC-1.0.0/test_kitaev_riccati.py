import unittest

import numpy as np

from qalc_kitaev_invariants import (
    kitaev_majorana_riccati_lyapunov,
    kitaev_majorana_transfer_lyapunov,
)


class KitaevRiccatiTests(unittest.TestCase):
    def test_clean_topological_and_trivial_limits(self):
        topological = kitaev_majorana_riccati_lyapunov(
            chemical_potential=0.0, disorder_amplitude=0.0, iterations=200,
        )
        self.assertAlmostEqual(topological["largest_lyapunov_exponent"], 0.5 * np.log(1.0 / 3.0), places=12)
        self.assertEqual(topological["majorana_riccati_index"], -1)

        trivial = kitaev_majorana_riccati_lyapunov(
            chemical_potential=3.0, disorder_amplitude=0.0, iterations=200,
        )
        self.assertGreater(trivial["largest_lyapunov_exponent"], 0.0)
        self.assertEqual(trivial["majorana_riccati_index"], 1)

    def test_critical_clean_point_is_undefined(self):
        result = kitaev_majorana_riccati_lyapunov(
            chemical_potential=2.0, disorder_amplitude=0.0, iterations=2000,
            zero_tolerance=5e-4,
        )
        self.assertLess(abs(result["largest_lyapunov_exponent"]), 5e-4)
        self.assertIsNone(result["majorana_riccati_index"])

    def test_projective_poles_are_finite_and_reported(self):
        result = kitaev_majorana_riccati_lyapunov(
            chemical_potential=0.0, disorder_amplitude=0.0, iterations=100,
        )
        self.assertGreater(result["projective_pole_count"], 0)
        self.assertTrue(np.isfinite(result["largest_lyapunov_exponent"]))

    def test_riccati_growth_matches_qr_on_matched_profiles(self):
        rng = np.random.default_rng(1729)
        for mu in (-1.2, 0.0, 1.7, 2.8):
            for n in (64, 257, 1024):
                profile = rng.normal(0.0, 0.65, size=n)
                amplitude = float(np.max(np.abs(profile))) + 1e-9
                qr = kitaev_majorana_transfer_lyapunov(
                    chemical_potential=mu, disorder_amplitude=amplitude,
                    iterations=n, seed=17, disorder_profile=profile,
                )
                riccati = kitaev_majorana_riccati_lyapunov(
                    chemical_potential=mu, disorder_amplitude=amplitude,
                    iterations=n, seed=17, disorder_profile=profile,
                )
                self.assertAlmostEqual(
                    qr["largest_lyapunov_exponent"],
                    riccati["largest_lyapunov_exponent"], places=11,
                )

    def test_invalid_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            kitaev_majorana_riccati_lyapunov(iterations=True)
        with self.assertRaises(ValueError):
            kitaev_majorana_riccati_lyapunov(pole_tolerance=0.0)
        with self.assertRaises(ValueError):
            kitaev_majorana_riccati_lyapunov(pairing=1.0)


if __name__ == "__main__":
    unittest.main()
