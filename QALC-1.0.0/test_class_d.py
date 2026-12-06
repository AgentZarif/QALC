"""Regression tests for Stage 10 class-D research diagnostics."""
from __future__ import annotations
import unittest
import numpy as np
from scipy import sparse

from qalc_bdg import particle_hole_residual
from qalc_class_d import (
    ClassDAnalysisError,
    boundary_twist_spectral_flow,
    class_d_pfaffian_parity,
    bdg_near_zero_localization,
    disorder_class_d_sweep,
    finite_size_bott_scaling,
    pfaffian,
)
from qalc_superconducting_topology import chiral_pwave_square_lattice, chiral_pwave_bulk_topology


class PfaffianTests(unittest.TestCase):
    def test_two_by_two_pfaffian(self):
        a = np.asarray([[0, 3.5], [-3.5, 0]], dtype=complex)
        self.assertAlmostEqual(pfaffian(a).real, 3.5)

    def test_four_by_four_pfaffian(self):
        a = np.asarray([
            [0, 2, 3, 5], [-2, 0, 7, 11],
            [-3, -7, 0, 13], [-5, -11, -13, 0],
        ], dtype=complex)
        # a12*a34 - a13*a24 + a14*a23
        self.assertAlmostEqual(pfaffian(a).real, 2 * 13 - 3 * 11 + 5 * 7)

    def test_pivoted_pfaffian_matches_permuted_matrix(self):
        a = np.asarray([
            [0, 1e-14, 2, 3], [-1e-14, 0, 5, 7],
            [-2, -5, 0, 11], [-3, -7, -11, 0],
        ], dtype=complex)
        expected = 1e-14 * 11 - 2 * 7 + 3 * 5
        self.assertAlmostEqual(pfaffian(a, tolerance=1e-16).real, expected, places=10)

    def test_random_complex_pfaffian_squares_to_determinant(self):
        rng = np.random.default_rng(314159)
        for dimension in (2, 4, 6, 8):
            raw = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
            antisymmetric = raw - raw.T
            value = pfaffian(antisymmetric, tolerance=1e-14)
            determinant = np.linalg.det(antisymmetric)
            self.assertLess(abs(value * value - determinant) / max(1.0, abs(determinant)), 1e-11)

    def test_rejects_nonskew_input(self):
        with self.assertRaises(ClassDAnalysisError):
            pfaffian(np.asarray([[0, 1], [1, 0]], dtype=complex))

    def test_rejects_odd_dimension(self):
        with self.assertRaises(ClassDAnalysisError):
            pfaffian(np.zeros((3, 3)))

    def test_four_trim_parity_agrees_with_chern_parity(self):
        for mu in (-5.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 5.0):
            with self.subTest(mu=mu):
                parity = class_d_pfaffian_parity(chemical_potential=mu)
                topology = chiral_pwave_bulk_topology(chemical_potential=mu, mesh_size=21)
                self.assertEqual(parity["chern_parity"], abs(topology["chern_number"]) % 2)
                self.assertEqual(parity["class_d_pfaffian_parity"], (-1) ** abs(topology["chern_number"]))
                self.assertEqual(len(parity["trim_records"]), 4)

    def test_gap_closing_pfaffian_is_undefined(self):
        for mu in (-4.0, 0.0, 4.0):
            with self.subTest(mu=mu), self.assertRaises(ClassDAnalysisError):
                class_d_pfaffian_parity(chemical_potential=mu)


class BoundaryTwistTests(unittest.TestCase):
    def test_twisted_models_retain_hermiticity_and_particle_hole_symmetry(self):
        for theta in (0.0, 0.31, 1.7, 2 * np.pi):
            model = chiral_pwave_square_lattice(5, 6, boundary="periodic", twist_x=theta, twist_y=0.23)
            self.assertLess(sparse.linalg.norm(model.hamiltonian - model.hamiltonian.getH()), 1e-12)
            self.assertLess(particle_hole_residual(model.hamiltonian), 1e-12)
            self.assertLess(sparse.linalg.norm(model.pairing_matrix + model.pairing_matrix.transpose()), 1e-12)

    def test_twist_scan_is_two_pi_periodic_and_phs_symmetric(self):
        result = boundary_twist_spectral_flow(5, 5, np.linspace(0, 2*np.pi, 9), direction="x")
        self.assertLess(result["two_pi_periodicity_relative_residual"], 1e-12)
        self.assertEqual(len(result["records"]), 9)
        self.assertTrue(all(r["particle_hole_residual"] < 1e-12 for r in result["records"]))
        self.assertGreater(result["minimum_positive_energy_over_scan"], 0.0)

    def test_x_and_y_twists_have_valid_spectral_records(self):
        angles = np.linspace(0, 2*np.pi, 5)
        for direction in ("x", "y"):
            result = boundary_twist_spectral_flow(4, 5, angles, direction=direction)
            self.assertEqual(result["direction"], direction)
            self.assertEqual(len(result["records"]), 5)
            self.assertTrue(all(len(r["levels_nearest_zero"]) == 8 for r in result["records"]))

    def test_rejects_invalid_twist_scan(self):
        with self.assertRaises(ClassDAnalysisError):
            boundary_twist_spectral_flow(4, 4, [0, 1, 0.5])
        with self.assertRaises(ClassDAnalysisError):
            boundary_twist_spectral_flow(4, 4, [0, 1], direction="z")

    def test_open_model_rejects_nonzero_twist(self):
        with self.assertRaises(ValueError):
            chiral_pwave_square_lattice(4, 4, boundary="open", twist_x=0.2)


class ScalingAndLocalizationTests(unittest.TestCase):
    def test_finite_size_bott_scaling_records_gaps_and_indices(self):
        result = finite_size_bott_scaling((4, 6), chemical_potential=-2.0)
        self.assertEqual([r["linear_size"] for r in result["size_summaries"]], [4, 6])
        self.assertTrue(all(r["index_mode"] == 1 for r in result["size_summaries"]))
        self.assertTrue(all(r["minimum_positive_energy_median"] > 0 for r in result["size_summaries"]))

    def test_disordered_finite_size_scaling_retains_all_seeds(self):
        result = finite_size_bott_scaling((4,), disorder_amplitude=0.2, seeds=(2, 7, 19))
        self.assertEqual(len(result["records"]), 3)
        self.assertEqual({r["seed"] for r in result["records"]}, {2, 7, 19})

    def test_localization_ipr_is_normalized(self):
        model = chiral_pwave_square_lattice(5, 5, boundary="periodic", disorder_amplitude=0.5, disorder_seed=9)
        result = bdg_near_zero_localization(model.hamiltonian, max_states=8)
        self.assertEqual(result["state_count"], 8)
        self.assertGreater(result["mean_ipr"], 0)
        self.assertLessEqual(result["mean_ipr"], 1.0)
        self.assertGreater(result["mean_participation_sites"], 1.0)
        self.assertIn("not a proof", result["interpretation"])

    def test_localization_rejects_phs_broken_matrix(self):
        bad = sparse.diags(np.arange(16, dtype=float), format="csr")
        with self.assertRaises(ClassDAnalysisError):
            bdg_near_zero_localization(bad)

    def test_disorder_scan_outputs_bott_gap_and_ipr(self):
        result = disorder_class_d_sweep((0.0, 1.0), seeds=(3, 8), nx=5, ny=5)
        self.assertEqual(len(result["records"]), 4)
        self.assertTrue(all("mean_near_zero_ipr" in row for row in result["records"]))
        self.assertEqual(len(result["disorder_summaries"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
