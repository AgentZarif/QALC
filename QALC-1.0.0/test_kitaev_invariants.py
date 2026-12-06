import unittest
import numpy as np

from qalc_kitaev_invariants import (
    KitaevInvariantError,
    kitaev_majorana_transfer_lyapunov,
    kitaev_ring_pfaffian_parity_switch,
)
from qalc_scattering import kitaev_chain_reflection_diagnostic


class KitaevIndependentInvariantTests(unittest.TestCase):
    def test_pfaffian_switch_matches_clean_analytic_phase_for_even_and_odd_rings(self):
        for n_sites in (12, 13, 24, 25):
            for mu, expected in ((-3.0, 1), (-1.0, -1), (1.0, -1), (3.0, 1)):
                result = kitaev_ring_pfaffian_parity_switch(
                    n_sites, chemical_potential=mu, pairing=0.5
                )
                self.assertEqual(result["periodic_antiperiodic_pfaffian_parity_switch"], expected)
                self.assertEqual(result["clean_analytic_topological_criterion"], expected == -1)

    def test_pfaffian_switch_is_undefined_at_clean_gap_closing(self):
        for n_sites in (12, 13):
            result = kitaev_ring_pfaffian_parity_switch(
                n_sites, chemical_potential=2.0, pairing=0.5
            )
            self.assertIsNone(result["periodic_antiperiodic_pfaffian_parity_switch"])
            self.assertTrue(result["clean_gapless_at_transition"])

    def test_majorana_recurrence_lyapunov_sign_matches_clean_phase(self):
        for mu, expected in ((-3.0, 1), (-1.0, -1), (1.0, -1), (3.0, 1)):
            result = kitaev_majorana_transfer_lyapunov(
                chemical_potential=mu, pairing=0.5, iterations=1200,
                zero_tolerance=0.02,
            )
            self.assertEqual(result["majorana_transfer_index"], expected)
            self.assertLess(result["exponent_sum_residual"], 1.0e-10)

    def test_majorana_recurrence_reports_critical_exponent_as_undefined(self):
        result = kitaev_majorana_transfer_lyapunov(
            chemical_potential=2.0, pairing=0.5, iterations=1200,
            zero_tolerance=0.02,
        )
        self.assertIsNone(result["majorana_transfer_index"])

    def test_matched_weak_disorder_three_way_agreement(self):
        n_sites, seed, mu, disorder = 64, 11, -1.0, 0.5
        profile = np.random.default_rng(seed).uniform(-disorder, disorder, n_sites)
        reflection = kitaev_chain_reflection_diagnostic(
            n_sites, chemical_potential=mu, pairing=0.5,
            disorder_amplitude=disorder, disorder_seed=seed,
            disorder_profile=profile,
        )
        pfaffian = kitaev_ring_pfaffian_parity_switch(
            n_sites, chemical_potential=mu, pairing=0.5,
            disorder_amplitude=disorder, disorder_seed=seed,
            disorder_profile=profile,
        )
        transfer = kitaev_majorana_transfer_lyapunov(
            chemical_potential=mu, pairing=0.5,
            disorder_amplitude=disorder, seed=seed,
            iterations=n_sites, disorder_profile=profile,
            zero_tolerance=0.02,
        )
        self.assertEqual(reflection["reflection_parity"], -1)
        self.assertEqual(pfaffian["periodic_antiperiodic_pfaffian_parity_switch"], -1)
        self.assertEqual(transfer["majorana_transfer_index"], -1)

    def test_disorder_profile_validation_and_real_pairing_scope(self):
        with self.assertRaises(KitaevInvariantError):
            kitaev_ring_pfaffian_parity_switch(12, disorder_amplitude=0.2,
                                               disorder_profile=np.zeros(11))
        with self.assertRaises(KitaevInvariantError):
            kitaev_majorana_transfer_lyapunov(pairing=0.5j, iterations=20)
        with self.assertRaises(KitaevInvariantError):
            kitaev_majorana_transfer_lyapunov(pairing=0.0, iterations=20)


if __name__ == "__main__":
    unittest.main()
