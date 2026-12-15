"""Regression tests for symmetry-resolved spin-chain exact diagonalization."""

import unittest

import numpy as np

from qalc_manybody import (
    HeisenbergChainED,
    ManyBodyError,
    SpinSectorBasis,
    hubbard_sector_dimension,
    spin_sector_dimension,
)


class ManyBodyDimensionTests(unittest.TestCase):
    def test_sector_dimension_formulas_are_model_specific(self) -> None:
        self.assertEqual(spin_sector_dimension(20, 10), 184756)
        self.assertEqual(hubbard_sector_dimension(14, 7, 7), 11778624)
        self.assertNotEqual(
            spin_sector_dimension(14, 7),
            hubbard_sector_dimension(14, 7, 7),
        )

    def test_basis_enumerates_only_requested_magnetization_sector(self) -> None:
        basis = SpinSectorBasis(5, 2)
        self.assertEqual(basis.dimension, 10)
        self.assertAlmostEqual(basis.magnetization, -0.5)
        states = [basis.state_at(index) for index in range(basis.dimension)]
        self.assertEqual(len(set(states)), basis.dimension)
        self.assertTrue(all(state.bit_count() == 2 for state in states))
        for index, state in enumerate(states):
            self.assertEqual(basis.index_of_state(state), index)

    def test_rejects_state_from_another_sector(self) -> None:
        basis = SpinSectorBasis(4, 2)
        with self.assertRaises(ManyBodyError):
            basis.index_of_state(0b0001)

    def test_dimension_guard_precedes_basis_enumeration(self) -> None:
        with self.assertRaisesRegex(ManyBodyError, "exceeding max_basis_states"):
            SpinSectorBasis(20, 10, max_basis_states=1000)

    def test_rejects_invalid_sector_and_limits(self) -> None:
        for args in ((0, 0), (4, -1), (4, 5)):
            with self.subTest(args=args):
                with self.assertRaises(ManyBodyError):
                    SpinSectorBasis(*args)
        with self.assertRaises(ManyBodyError):
            SpinSectorBasis(64, 1)
        with self.assertRaises(ManyBodyError):
            spin_sector_dimension(4, 5)
        with self.assertRaises(ManyBodyError):
            hubbard_sector_dimension(4, 2, 5)


class HeisenbergChainEDTests(unittest.TestCase):
    def test_two_site_isotropic_chain_has_singlet_and_triplet_energies(self) -> None:
        model = HeisenbergChainED(2, n_up=1)
        result = model.lowest_eigenpairs(k=2)
        np.testing.assert_allclose(
            result.eigenvalues,
            [-0.75, 0.25],
            rtol=0.0,
            atol=1e-12,
        )
        self.assertLess(float(np.max(result.residuals)), 1e-12)
        self.assertEqual(model.dimension, 2)
        self.assertTrue(model.validation.valid)

    def test_four_site_open_chain_ground_energy(self) -> None:
        model = HeisenbergChainED(4, n_up=2)
        result = model.lowest_eigenpairs()
        self.assertAlmostEqual(float(result.eigenvalues[0]), -1.6160254037844388, places=11)
        self.assertLess(float(result.residuals[0]), 1e-10)
        self.assertEqual(result.method, "sparse_eigsh")

    def test_periodic_four_site_chain_ground_energy(self) -> None:
        model = HeisenbergChainED(4, n_up=2, periodic=True)
        result = model.lowest_eigenpairs()
        self.assertAlmostEqual(float(result.eigenvalues[0]), -2.0, places=11)

    def test_longitudinal_field_shifts_a_fixed_sector_uniformly(self) -> None:
        zero_field = HeisenbergChainED(4, n_up=3)
        finite_field = HeisenbergChainED(4, n_up=3, field_z=0.4)
        e0 = zero_field.lowest_eigenpairs(k=2).eigenvalues
        e1 = finite_field.lowest_eigenpairs(k=2).eigenvalues
        np.testing.assert_allclose(e1 - e0, 0.4, rtol=0.0, atol=1e-12)

    def test_isotropic_exchange_is_hermitian_and_sparse(self) -> None:
        model = HeisenbergChainED(10, n_up=5)
        matrix = model.hamiltonian.assemble()
        difference = matrix - matrix.getH()
        self.assertEqual(difference.nnz, 0)
        self.assertLess(model.csr_storage_bytes, model.dense_matrix_bytes)
        self.assertGreater(model.nonzero_count, model.dimension)

    def test_large_sector_uses_sparse_lanczos(self) -> None:
        model = HeisenbergChainED(18, n_up=9)
        result = model.lowest_eigenpairs()
        self.assertEqual(model.dimension, 48620)
        self.assertEqual(result.method, "sparse_eigsh")
        self.assertLess(float(result.residuals[0]), 1e-8)

    def test_zero_exchange_is_a_valid_degenerate_hamiltonian(self) -> None:
        model = HeisenbergChainED(3, n_up=1, exchange_xy=0.0, exchange_z=0.0)
        result = model.lowest_eigenpairs(k=2)
        np.testing.assert_allclose(result.eigenvalues, [0.0, 0.0], atol=1e-12)

    def test_rejects_ambiguous_small_periodic_chain_and_invalid_parameters(self) -> None:
        with self.assertRaises(ManyBodyError):
            HeisenbergChainED(2, periodic=True)
        with self.assertRaises(ManyBodyError):
            HeisenbergChainED(4, exchange_xy=True)
        with self.assertRaises(ManyBodyError):
            HeisenbergChainED(4, field_z=float("nan"))
        with self.assertRaises(ManyBodyError):
            HeisenbergChainED(4, periodic=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
