import tempfile
import unittest

from stage14_kitaev_reflection_audit import run_stage14


class Stage14AuditTests(unittest.TestCase):
    def test_small_audit_is_reproducible_and_checks_clean_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_stage14(
                tmp, lengths=(20, 32), chemical_potentials=(-3.0, -2.0, -1.0),
                disorder_amplitudes=(0.0, 0.4), seeds=(9,),
                transfer_iterations=120, transfer_burn_in=20,
            )
        summary = result["summary"]
        self.assertEqual(summary["counts"]["finite_chain_samples"], 12)
        self.assertEqual(summary["counts"]["clean_analytic_comparisons"], 4)
        self.assertEqual(summary["counts"]["clean_analytic_parity_agreements"], 4)
        self.assertLess(summary["residual_maxima"]["scattering_unitarity"], 1.0e-9)


if __name__ == "__main__":
    unittest.main()
