import unittest
import numpy as np

from qalc_kitaev_invariants import (
    kitaev_majorana_transfer_lyapunov,
    kitaev_majorana_transfer_lyapunov_grid,
)


class KitaevInvariantGridTests(unittest.TestCase):
    def test_grid_matches_scalar_solver_for_clean_and_disordered_profiles(self):
        mus = (-2.5, -1.0, 0.0, 1.5, 2.0, 2.75)
        for disorder in (0.0, 1.25):
            profile = (np.zeros(96) if disorder == 0.0 else
                       np.random.default_rng(23).uniform(-disorder, disorder, 96))
            batch = kitaev_majorana_transfer_lyapunov_grid(
                mus, disorder_amplitude=disorder,
                seed=23, iterations=96, disorder_profile=profile,
                zero_tolerance=0.03,
            )
            for i, mu in enumerate(mus):
                scalar = kitaev_majorana_transfer_lyapunov(
                    chemical_potential=mu, disorder_amplitude=disorder,
                    seed=23, iterations=96, disorder_profile=profile,
                    zero_tolerance=0.03,
                )
                self.assertAlmostEqual(
                    batch["largest_lyapunov_exponents"][i],
                    scalar["largest_lyapunov_exponent"], places=12,
                )
                self.assertAlmostEqual(
                    batch["smallest_lyapunov_exponents"][i],
                    scalar["smallest_lyapunov_exponent"], places=12,
                )
                self.assertAlmostEqual(
                    batch["exponent_sum_residuals"][i],
                    scalar["exponent_sum_residual"], places=12,
                )

    def test_batch_rejects_empty_or_nonfinite_grid(self):
        for grid in ([], [0.0, float("nan")]):
            with self.assertRaises(ValueError):
                kitaev_majorana_transfer_lyapunov_grid(grid, iterations=8)


if __name__ == "__main__":
    unittest.main()
