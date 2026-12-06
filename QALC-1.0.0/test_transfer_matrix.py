"""Tests for quasi-1D transfer-matrix localization diagnostics."""
from __future__ import annotations
import unittest

import numpy as np

from qalc_superconducting_topology import chiral_pwave_square_lattice
from qalc_transfer_matrix import (
    TransferMatrixError,
    chiral_pwave_strip_blocks,
    clean_strip_bloch_gap,
    chiral_pwave_transfer_matrix_lyapunov,
    quasi1d_localization_sweep,
)


class StripBlockTests(unittest.TestCase):
    def test_clean_column_blocks_reconstruct_finite_square_bdg_matrix(self):
        nx, ny = 4, 3
        blocks = chiral_pwave_strip_blocks(ny, np.zeros((nx, ny)), chemical_potential=-2.0)
        model = chiral_pwave_square_lattice(nx, ny, boundary="open", chemical_potential=-2.0)
        n_sites = nx * ny
        # Reorder particle-first global basis to column-local (particles, holes) blocks.
        permutation = []
        for x in range(nx):
            particle = [y * nx + x for y in range(ny)]
            permutation.extend(particle)
            permutation.extend(n_sites + value for value in particle)
        actual = model.hamiltonian.toarray()[np.ix_(permutation, permutation)]
        block_size = 2 * ny
        expected = np.zeros_like(actual)
        for x, diagonal in enumerate(blocks.diagonal_blocks):
            current = slice(x * block_size, (x + 1) * block_size)
            expected[current, current] = diagonal
            if x + 1 < nx:
                following = slice((x + 1) * block_size, (x + 2) * block_size)
                expected[current, following] = blocks.forward_block
                expected[following, current] = blocks.forward_block.conjugate().T
        self.assertLess(np.linalg.norm(actual - expected), 1e-13)

    def test_disordered_column_blocks_reconstruct_same_finite_model(self):
        nx, ny, seed, disorder = 5, 3, 41, 0.35
        model = chiral_pwave_square_lattice(
            nx, ny, boundary="open", chemical_potential=-1.7,
            disorder_amplitude=disorder, disorder_seed=seed,
        )
        profile = (model.normal_hamiltonian.diagonal().real - 1.7).reshape(ny, nx).T
        blocks = chiral_pwave_strip_blocks(
            ny, profile, chemical_potential=-1.7,
        )
        n_sites = nx * ny
        permutation = []
        for x in range(nx):
            particle = [y * nx + x for y in range(ny)]
            permutation.extend(particle)
            permutation.extend(n_sites + value for value in particle)
        actual = model.hamiltonian.toarray()[np.ix_(permutation, permutation)]
        block_size = 2 * ny
        expected = np.zeros_like(actual)
        for x, diagonal in enumerate(blocks.diagonal_blocks):
            current = slice(x * block_size, (x + 1) * block_size)
            expected[current, current] = diagonal
            if x + 1 < nx:
                following = slice((x + 1) * block_size, (x + 2) * block_size)
                expected[current, following] = blocks.forward_block
                expected[following, current] = blocks.forward_block.conjugate().T
        self.assertLess(np.linalg.norm(actual - expected), 1e-13)

    def test_clean_finite_width_band_gap_flags_near_gapless_width_four_strip(self):
        gaps = [clean_strip_bloch_gap(width, chemical_potential=-1.5, mesh_size=2001)
                for width in (1, 2, 3, 4)]
        self.assertTrue(all(result["minimum_positive_energy_sampled"] > 0.0 for result in gaps))
        self.assertLess(gaps[3]["minimum_positive_energy_sampled"], 0.03)
        self.assertGreater(gaps[0]["minimum_positive_energy_sampled"], gaps[3]["minimum_positive_energy_sampled"])

    def test_invalid_profile_shape_or_nonfinite_values_rejected(self):
        with self.assertRaises(TransferMatrixError):
            chiral_pwave_strip_blocks(3, np.zeros((4, 2)))
        bad = np.zeros((4, 3)); bad[1, 2] = np.nan
        with self.assertRaises(TransferMatrixError):
            chiral_pwave_strip_blocks(3, bad)


class LyapunovTests(unittest.TestCase):
    def test_width_one_kitaev_chain_matches_analytic_zero_energy_exponent(self):
        result = chiral_pwave_transfer_matrix_lyapunov(
            1, hopping=1.0, chemical_potential=0.0, pairing=0.5,
            iterations=1200, burn_in=100,
        )
        # At mu=0, t>|Delta|, |r|=sqrt((t-|Delta|)/(t+|Delta|)); gamma=-log|r|.
        expected = 0.5 * np.log((1.0 + 0.5) / (1.0 - 0.5))
        self.assertAlmostEqual(result["smallest_positive_lyapunov_exponent"], expected, places=10)
        self.assertAlmostEqual(result["quasi_1d_localization_length"], 1.0 / expected, places=10)

    def test_clean_zero_energy_exponents_pair_under_particle_hole_symmetry(self):
        result = chiral_pwave_transfer_matrix_lyapunov(
            3, chemical_potential=-1.5, pairing=0.5,
            iterations=1500, burn_in=100,
        )
        exponents = np.asarray(result["lyapunov_exponents_ascending"])
        self.assertEqual(result["positive_exponent_count"], result["expected_positive_exponent_count"])
        self.assertLess(np.max(np.abs(exponents + exponents[::-1])), 1e-3)
        self.assertGreater(result["smallest_positive_lyapunov_exponent"], 0.0)
        self.assertGreater(result["normalized_localization_length_xi_over_width"], 0.0)
        self.assertLess(result["zero_energy_exponent_pairing_residual"], 1.0e-3)

    def test_disordered_transfer_matrix_is_reproducible(self):
        kwargs = dict(
            transverse_width=2, chemical_potential=-1.5, disorder_amplitude=0.8,
            seed=123, iterations=800, burn_in=100,
        )
        first = chiral_pwave_transfer_matrix_lyapunov(**kwargs)
        second = chiral_pwave_transfer_matrix_lyapunov(**kwargs)
        self.assertEqual(first["lyapunov_exponents_ascending"], second["lyapunov_exponents_ascending"])
        self.assertEqual(first["zero_energy_exponent_pairing_residual"], second["zero_energy_exponent_pairing_residual"])

    def test_explicit_disorder_profile_shape_and_amplitude_are_checked(self):
        with self.assertRaises(TransferMatrixError):
            chiral_pwave_transfer_matrix_lyapunov(2, disorder_amplitude=0.5, disorder_profile=np.zeros((20, 2)), iterations=100, burn_in=10)
        with self.assertRaises(TransferMatrixError):
            chiral_pwave_transfer_matrix_lyapunov(2, disorder_amplitude=0.5, disorder_profile=np.full((110, 2), 0.6), iterations=100, burn_in=10)

    def test_energy_off_zero_does_not_claim_zero_energy_pairing_test(self):
        result = chiral_pwave_transfer_matrix_lyapunov(
            2, chemical_potential=-1.5, energy=0.1, iterations=500, burn_in=50,
        )
        self.assertIsNone(result["zero_energy_exponent_pairing_residual"])

    def test_singular_longitudinal_transfer_block_rejected(self):
        with self.assertRaises(TransferMatrixError):
            chiral_pwave_transfer_matrix_lyapunov(2, hopping=1.0, pairing=1.0, iterations=100)

    def test_bad_parameters_rejected(self):
        with self.assertRaises(TransferMatrixError):
            chiral_pwave_transfer_matrix_lyapunov(2, disorder_amplitude=-0.1)
        with self.assertRaises(TransferMatrixError):
            chiral_pwave_transfer_matrix_lyapunov(2, seed=1.5)


class SweepTests(unittest.TestCase):
    def test_small_width_disorder_sweep_retains_seed_level_records(self):
        result = quasi1d_localization_sweep(
            widths=(1, 2), disorder_amplitudes=(0.0, 0.5), seeds=(3, 7),
            chemical_potential=0.0, iterations=350, burn_in=50,
        )
        self.assertEqual(len(result["records"]), 8)
        self.assertEqual(len(result["summaries"]), 4)
        self.assertTrue(all(row["sample_count"] == 2 for row in result["summaries"]))
        self.assertIn("not establish a 2D", result["interpretation"])

    def test_duplicate_or_empty_sweep_inputs_rejected(self):
        with self.assertRaises(TransferMatrixError):
            quasi1d_localization_sweep(widths=(2, 2), iterations=200)
        with self.assertRaises(TransferMatrixError):
            quasi1d_localization_sweep(seeds=(), iterations=200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
