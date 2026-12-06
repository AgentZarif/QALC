import unittest
import numpy as np

from qalc_scattering import ScatteringError, kitaev_chain_reflection_diagnostic


class KitaevReflectionTests(unittest.TestCase):
    def test_clean_trivial_and_topological_parities(self):
        trivial = kitaev_chain_reflection_diagnostic(48, chemical_potential=-3.0, pairing=0.5)
        topological = kitaev_chain_reflection_diagnostic(48, chemical_potential=-1.0, pairing=0.5)
        self.assertEqual(trivial["reflection_parity"], 1)
        self.assertEqual(topological["reflection_parity"], -1)
        self.assertFalse(trivial["clean_analytic_topological_criterion"])
        self.assertTrue(topological["clean_analytic_topological_criterion"])

    def test_critical_chain_is_not_forced_into_a_parity(self):
        critical = kitaev_chain_reflection_diagnostic(48, chemical_potential=-2.0, pairing=0.5)
        self.assertIsNone(critical["reflection_parity"])
        self.assertGreater(critical["reflection_unitarity_residual"], 1.0e-8)
        self.assertIsNone(critical["clean_analytic_topological_criterion"])

    def test_scattering_is_unitary_and_particle_hole_symmetric(self):
        result = kitaev_chain_reflection_diagnostic(32, chemical_potential=-1.0, pairing=0.5)
        self.assertLess(result["scattering_unitarity_residual"], 1.0e-10)
        self.assertLess(result["scattering_particle_hole_residual"], 1.0e-10)
        self.assertLess(result["reflection_particle_hole_residual"], 1.0e-10)
        self.assertLess(result["majorana_reality_residual"], 1.0e-10)

    def test_parity_is_stable_over_lead_couplings_in_gapped_regimes(self):
        for coupling in (0.2, 0.8, 2.0):
            trivial = kitaev_chain_reflection_diagnostic(48, chemical_potential=3.0,
                                                         pairing=0.5, coupling=coupling)
            topological = kitaev_chain_reflection_diagnostic(48, chemical_potential=1.0,
                                                             pairing=0.5, coupling=coupling)
            self.assertEqual(trivial["reflection_parity"], 1)
            self.assertEqual(topological["reflection_parity"], -1)

    def test_seeded_disorder_is_reproducible_and_matched_profile_is_returned(self):
        a = kitaev_chain_reflection_diagnostic(36, chemical_potential=-1.0,
                                               disorder_amplitude=0.4, disorder_seed=17)
        b = kitaev_chain_reflection_diagnostic(36, chemical_potential=-1.0,
                                               disorder_amplitude=0.4, disorder_seed=17)
        self.assertEqual(a["disorder_profile"], b["disorder_profile"])
        self.assertEqual(a["reflection_parity"], b["reflection_parity"])
        c = kitaev_chain_reflection_diagnostic(36, chemical_potential=-1.0,
                                               disorder_amplitude=0.4, disorder_seed=99,
                                               disorder_profile=a["disorder_profile"])
        self.assertEqual(a["reflection_parity"], c["reflection_parity"])

    def test_gapless_unpaired_chain_is_not_mislabeled_trivial(self):
        result = kitaev_chain_reflection_diagnostic(32, chemical_potential=0.0, pairing=0.0)
        self.assertIsNone(result["clean_analytic_topological_criterion"])

    def test_nonzero_energy_is_rejected_for_zero_energy_invariant(self):
        with self.assertRaises(ScatteringError):
            kitaev_chain_reflection_diagnostic(24, energy=0.1)

    def test_rejects_bad_profiles_and_parameters(self):
        with self.assertRaises(ScatteringError):
            kitaev_chain_reflection_diagnostic(12, disorder_amplitude=0.1,
                                               disorder_profile=np.ones(11))
        with self.assertRaises(ScatteringError):
            kitaev_chain_reflection_diagnostic(12, disorder_amplitude=0.1,
                                               disorder_profile=np.ones(12))
        with self.assertRaises(ScatteringError):
            kitaev_chain_reflection_diagnostic(1)


if __name__ == "__main__":
    unittest.main()
