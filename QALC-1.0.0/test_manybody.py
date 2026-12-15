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


class ManyBodyObservableTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = HeisenbergChainED(2, n_up=1)
        result = self.model.lowest_eigenpairs(k=2)
        self.singlet = result.eigenvectors[:, 0]

    def test_two_site_singlet_correlations_match_spin_algebra(self) -> None:
        for component in ("x", "y", "z"):
            with self.subTest(component=component):
                self.assertAlmostEqual(
                    self.model.spin_correlation(self.singlet, 0, 1, component),
                    -0.25,
                    places=12,
                )
        self.assertAlmostEqual(
            self.model.spin_dot_correlation(self.singlet, 0, 1),
            -0.75,
            places=12,
        )
        self.assertAlmostEqual(self.model.spin_expectation(self.singlet, 0, "z"), 0.0)
        self.assertAlmostEqual(self.model.spin_expectation(self.singlet, 1, "x"), 0.0)

    def test_correlation_matrix_is_symmetric_and_has_spin_half_diagonal(self) -> None:
        matrix = self.model.spin_correlation_matrix(self.singlet, "z")
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-14)
        np.testing.assert_allclose(np.diag(matrix), [0.25, 0.25], atol=1e-14)
        self.assertAlmostEqual(matrix[0, 1], -0.25, places=12)

    def test_singlet_one_site_density_matrix_and_entropy(self) -> None:
        density = self.model.reduced_density_matrix(self.singlet, [0])
        np.testing.assert_allclose(
            density,
            0.5 * np.eye(2, dtype=np.complex128),
            atol=1e-12,
        )
        self.assertAlmostEqual(float(np.trace(density).real), 1.0, places=12)
        self.assertAlmostEqual(
            self.model.entanglement_entropy(self.singlet, [0]),
            1.0,
            places=12,
        )
        self.assertAlmostEqual(
            self.model.entanglement_entropy(self.singlet, [0], base=np.e),
            np.log(2.0),
            places=12,
        )

    def test_full_system_is_pure_and_empty_subsystem_has_zero_entropy(self) -> None:
        full_density = self.model.reduced_density_matrix(self.singlet, [0, 1])
        self.assertEqual(np.linalg.matrix_rank(full_density, tol=1e-10), 1)
        self.assertAlmostEqual(
            self.model.entanglement_entropy(self.singlet, [0, 1]),
            0.0,
            places=12,
        )
        self.assertAlmostEqual(
            self.model.entanglement_entropy(self.singlet, []),
            0.0,
            places=12,
        )

    def test_reduced_density_matrix_respects_requested_site_order(self) -> None:
        rho_01 = self.model.reduced_density_matrix(self.singlet, [0, 1])
        rho_10 = self.model.reduced_density_matrix(self.singlet, [1, 0])
        permutation = np.asarray([0, 2, 1, 3])
        np.testing.assert_allclose(
            rho_10,
            rho_01[np.ix_(permutation, permutation)],
            atol=1e-12,
        )

    def test_fully_polarized_product_state_has_zero_entropy(self) -> None:
        polarized = HeisenbergChainED(4, n_up=4)
        state = np.asarray([1.0 + 0.0j])
        self.assertAlmostEqual(
            polarized.entanglement_entropy(state, [0, 2]),
            0.0,
        )
        self.assertAlmostEqual(
            polarized.spin_dot_correlation(state, 0, 1),
            0.25,
        )

    def test_observables_reject_bad_state_and_subsystem(self) -> None:
        with self.assertRaisesRegex(ManyBodyError, "normalized"):
            self.model.entanglement_entropy([2.0, 0.0], [0])
        with self.assertRaises(ManyBodyError):
            self.model.spin_correlation(self.singlet, 0, 2)
        with self.assertRaises(ManyBodyError):
            self.model.spin_correlation(self.singlet, 0, 1, "q")
        with self.assertRaises(ManyBodyError):
            self.model.spin_correlation(self.singlet, 0, 1, [])
        for sites in ([0, 0], [2], ["0"], 1):
            with self.subTest(sites=sites):
                with self.assertRaises(ManyBodyError):
                    self.model.reduced_density_matrix(self.singlet, sites)

    def test_subsystem_dimension_guard_and_entropy_base(self) -> None:
        with self.assertRaisesRegex(ManyBodyError, "exceeds"):
            self.model.reduced_density_matrix(
                self.singlet,
                [0, 1],
                max_subsystem_dimension=2,
            )
        with self.assertRaises(ManyBodyError):
            self.model.entanglement_entropy(self.singlet, [0], base=1.0)
        with self.assertRaises(ManyBodyError):
            self.model.entanglement_entropy(self.singlet, [0], base=0.0)

    def test_six_site_ground_state_has_nontrivial_half_chain_entropy(self) -> None:
        model = HeisenbergChainED(6, n_up=3)
        ground = model.lowest_eigenpairs().eigenvectors[:, 0]
        entropy = model.entanglement_entropy(ground, [0, 1, 2])
        self.assertGreater(entropy, 0.5)
        self.assertLess(entropy, 2.0)
        self.assertAlmostEqual(
            model.spin_dot_correlation(ground, 0, 1),
            model.spin_dot_correlation(ground, 4, 5),
            places=10,
        )


class ManyBodyConvergenceDiagnosticTests(unittest.TestCase):
    def test_singlet_has_exact_energy_and_zero_variance(self) -> None:
        model = HeisenbergChainED(2, n_up=1)
        ground = model.lowest_eigenpairs(k=2).eigenvectors[:, 0]
        self.assertAlmostEqual(model.energy_expectation(ground), -0.75, places=12)
        self.assertLess(model.energy_variance(ground), 1e-12)

    def test_non_eigenstate_has_positive_energy_variance(self) -> None:
        model = HeisenbergChainED(2, n_up=1)
        basis_state = np.asarray([1.0 + 0.0j, 0.0 + 0.0j])
        self.assertAlmostEqual(model.energy_expectation(basis_state), -0.25, places=12)
        self.assertAlmostEqual(model.energy_variance(basis_state), 0.25, places=12)

    def test_entanglement_profile_uses_pure_state_complement_symmetry(self) -> None:
        model = HeisenbergChainED(6, n_up=3)
        ground = model.lowest_eigenpairs().eigenvectors[:, 0]
        profile = model.entanglement_profile(ground)
        self.assertEqual(profile.shape, (5,))
        np.testing.assert_allclose(profile, profile[::-1], atol=1e-10)
        self.assertAlmostEqual(
            profile[2],
            model.entanglement_entropy(ground, [0, 1, 2]),
            places=12,
        )

    def test_convergence_diagnostics_reject_unnormalized_state(self) -> None:
        model = HeisenbergChainED(2, n_up=1)
        with self.assertRaisesRegex(ManyBodyError, "normalized"):
            model.energy_expectation([2.0, 0.0])
        with self.assertRaisesRegex(ManyBodyError, "normalized"):
            model.energy_variance([2.0, 0.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
