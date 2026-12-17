"""Optional integration tests for the Quimb DMRG bridge."""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from qalc_manybody import HeisenbergChainED, ManyBodyError
from qalc_tensornetwork import (
    QuimbBackendUnavailableError,
    run_quimb_dmrg,
)


HAS_QUIMB = importlib.util.find_spec("quimb") is not None


class QuimbBridgeValidationTests(unittest.TestCase):
    def test_rejects_models_outside_the_declared_scope(self) -> None:
        anisotropic = HeisenbergChainED(4, 2, exchange_xy=1.0, exchange_z=0.5)
        with self.assertRaises(ManyBodyError):
            run_quimb_dmrg(anisotropic)

        finite_field = HeisenbergChainED(4, 2, field_z=0.1)
        with self.assertRaises(ManyBodyError):
            run_quimb_dmrg(finite_field)

        periodic = HeisenbergChainED(4, 2, periodic=True)
        with self.assertRaises(ManyBodyError):
            run_quimb_dmrg(periodic)

        nonzero_sector = HeisenbergChainED(4, 3)
        with self.assertRaises(ManyBodyError):
            run_quimb_dmrg(nonzero_sector)

        odd_chain = HeisenbergChainED(3, 1)
        with self.assertRaises(ManyBodyError):
            run_quimb_dmrg(odd_chain)

    def test_rejects_invalid_schedules_before_backend_import(self) -> None:
        model = HeisenbergChainED(4, 2)
        with self.assertRaises(ManyBodyError):
            run_quimb_dmrg(model, bond_dimensions=[])
        with self.assertRaises(ManyBodyError):
            run_quimb_dmrg(model, bond_dimensions=(8, 4))
        with self.assertRaises(ManyBodyError):
            run_quimb_dmrg(model, cutoff=0.0)
        with self.assertRaises(ManyBodyError):
            run_quimb_dmrg(model, max_sweeps=0)

    @unittest.skipIf(HAS_QUIMB, "Quimb is installed")
    def test_missing_optional_dependency_has_install_hint(self) -> None:
        model = HeisenbergChainED(4, 2)
        with self.assertRaisesRegex(
            QuimbBackendUnavailableError, "tensornetwork"
        ):
            run_quimb_dmrg(model)


@unittest.skipUnless(HAS_QUIMB, "install the optional Quimb backend to run DMRG")
class QuimbDMRGIntegrationTests(unittest.TestCase):
    def test_small_chain_matches_fixed_sector_exact_diagonalization(self) -> None:
        model = HeisenbergChainED(4, 2, exchange_xy=1.0, exchange_z=1.0)
        exact_eigenpair = model.lowest_eigenpairs(k=1)
        exact_energy = float(exact_eigenpair.eigenvalues[0])
        exact_state = exact_eigenpair.eigenvectors[:, 0]
        exact_correlations = tuple(
            model.spin_dot_correlation(exact_state, site, site + 1)
            for site in range(model.n_sites - 1)
        )
        exact_entropy_profile = model.entanglement_profile(exact_state)

        result = run_quimb_dmrg(
            model,
            bond_dimensions=(2, 4, 8),
            cutoff=1.0e-12,
            tolerance=1.0e-10,
            max_sweeps=8,
        )

        self.assertTrue(result.converged, result.energy_history)
        self.assertLess(abs(result.energy - exact_energy), 1.0e-8)
        self.assertLess(abs(result.state_energy_expectation - exact_energy), 1.0e-8)
        self.assertLess(abs(result.state_energy_expectation - result.energy), 1.0e-8)
        self.assertLess(result.energy_variance, 1.0e-8)
        self.assertTrue(result.energy_history)
        self.assertLess(abs(result.total_sz_expectation), 1.0e-8)
        self.assertGreaterEqual(result.sweep_count, 1)
        self.assertEqual(len(result.observed_bond_dimensions), model.n_sites - 1)
        self.assertTrue(all(value >= 1 for value in result.observed_bond_dimensions))
        self.assertLessEqual(result.max_observed_bond_dimension, 8)
        self.assertGreaterEqual(result.dmrg_solve_seconds, 0.0)
        np.testing.assert_allclose(
            result.spin_dot_correlations, exact_correlations, rtol=0.0, atol=1.0e-8
        )
        np.testing.assert_allclose(
            result.entanglement_profile_bits,
            exact_entropy_profile,
            rtol=0.0,
            atol=1.0e-8,
        )

    def test_six_site_energy_matches_exact_diagonalization(self) -> None:
        model = HeisenbergChainED(6, 3)
        exact_eigenpair = model.lowest_eigenpairs(k=1)
        exact_energy = float(exact_eigenpair.eigenvalues[0])
        exact_state = exact_eigenpair.eigenvectors[:, 0]
        exact_correlations = tuple(
            model.spin_dot_correlation(exact_state, site, site + 1)
            for site in range(model.n_sites - 1)
        )
        exact_entropy_profile = model.entanglement_profile(exact_state)
        result = run_quimb_dmrg(
            model,
            bond_dimensions=(4, 8, 16),
            cutoff=1.0e-11,
            tolerance=1.0e-10,
            max_sweeps=8,
        )
        # The MPS variational energy should not undercut the exact ground
        # energy except by negligible floating-point error.
        self.assertGreaterEqual(result.energy, exact_energy - 1.0e-9)
        self.assertLess(abs(result.energy - exact_energy), 1.0e-7)
        self.assertLess(abs(result.state_energy_expectation - exact_energy), 1.0e-7)
        self.assertLess(abs(result.state_energy_expectation - result.energy), 1.0e-8)
        self.assertLess(result.energy_variance, 1.0e-7)
        self.assertGreaterEqual(result.energy_variance, 0.0)
        self.assertLess(abs(result.total_sz_expectation), 1.0e-8)
        self.assertEqual(len(result.observed_bond_dimensions), model.n_sites - 1)
        self.assertTrue(all(value >= 1 for value in result.observed_bond_dimensions))
        self.assertLessEqual(result.max_observed_bond_dimension, 16)
        self.assertGreaterEqual(result.dmrg_solve_seconds, 0.0)
        np.testing.assert_allclose(
            result.spin_dot_correlations, exact_correlations, rtol=0.0, atol=1.0e-7
        )
        np.testing.assert_allclose(
            result.entanglement_profile_bits,
            exact_entropy_profile,
            rtol=0.0,
            atol=1.0e-7,
        )

    def test_eight_site_chain_matches_energy_and_observable_profiles(self) -> None:
        model = HeisenbergChainED(8, 4)
        exact_eigenpair = model.lowest_eigenpairs(k=1)
        exact_energy = float(exact_eigenpair.eigenvalues[0])
        exact_state = exact_eigenpair.eigenvectors[:, 0]
        exact_correlations = tuple(
            model.spin_dot_correlation(exact_state, site, site + 1)
            for site in range(model.n_sites - 1)
        )
        exact_entropy_profile = model.entanglement_profile(exact_state)
        result = run_quimb_dmrg(
            model,
            bond_dimensions=(4, 8, 16, 32),
            cutoff=1.0e-11,
            tolerance=1.0e-10,
            max_sweeps=10,
        )
        self.assertTrue(result.converged, result.energy_history)
        self.assertLess(abs(result.energy - exact_energy), 1.0e-7)
        self.assertLess(result.energy_variance, 1.0e-7)
        np.testing.assert_allclose(
            result.spin_dot_correlations, exact_correlations, rtol=0.0, atol=1.0e-7
        )
        np.testing.assert_allclose(
            result.entanglement_profile_bits,
            exact_entropy_profile,
            rtol=0.0,
            atol=1.0e-7,
        )
        self.assertEqual(len(result.observed_bond_dimensions), model.n_sites - 1)


if __name__ == "__main__":
    unittest.main()
