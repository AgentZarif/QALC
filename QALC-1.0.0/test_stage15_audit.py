import tempfile
import unittest

from stage15_kitaev_threeway_audit import run_stage15


class Stage15AuditTests(unittest.TestCase):
    def test_small_stage15_audit_records_three_independent_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_stage15(
                tmp, lengths=(16, 24), chemical_potentials=(-3.0, -1.0),
                disorder_amplitudes=(0.0, 0.4), seeds=(7,),
                transfer_zero_tolerance=0.04,
            )
        summary = result["summary"]
        self.assertEqual(summary["counts"]["samples"], 8)
        self.assertEqual(summary["clean_analytic_checks"]["samples"], 4)
        self.assertEqual(summary["clean_analytic_checks"]["pfaffian_matches_analytic"], 4)
        self.assertEqual(summary["clean_analytic_checks"]["transfer_matches_analytic"], 4)
        self.assertLess(summary["residual_maxima"]["full_scattering_unitarity"], 1.0e-9)


if __name__ == "__main__":
    unittest.main()
