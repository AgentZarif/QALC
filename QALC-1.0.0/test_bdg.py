"""Analytic and structural tests for QALC BdG/Nambu implementations."""
from __future__ import annotations

import unittest
import numpy as np
from scipy import sparse

from qalc_bdg import (
    BdGError,
    NambuBasis,
    bdg_hamiltonian,
    kitaev_bloch_hamiltonian,
    kitaev_chain_bdg,
    kitaev_chain_pairing,
    kitaev_is_topological,
    kitaev_positive_energy,
    majorana_edge_diagnostics,
    particle_hole_residual,
    particle_hole_unitary,
)


class NambuBasisTests(unittest.TestCase):
    def test_particle_and_hole_ordering(self):
        basis = NambuBasis(4)
        self.assertEqual(basis.dimension, 8)
        self.assertEqual(basis.particle_index(3), 3)
        self.assertEqual(basis.hole_index(3), 7)

    def test_particle_hole_unitary_is_involutory_and_unitary(self):
        tau_x = particle_hole_unitary(5)
        identity = sparse.identity(10, format="csr", dtype=np.complex128)
        self.assertLess(sparse.linalg.norm(tau_x @ tau_x - identity), 1e-14)
        self.assertLess(sparse.linalg.norm(tau_x.getH() @ tau_x - identity), 1e-14)


class BdGAssemblyTests(unittest.TestCase):
    def test_pairing_builder_is_antisymmetric_for_open_and_periodic_chains(self):
        for boundary in ("open", "periodic"):
            delta = kitaev_chain_pairing(7, 0.3 + 0.2j, boundary=boundary)
            self.assertLess(sparse.linalg.norm(delta + delta.transpose()), 1e-14)

    def test_bdg_is_hermitian_and_particle_hole_symmetric(self):
        matrix = kitaev_chain_bdg(13, hopping=1.2, chemical_potential=0.4, pairing=0.7 + 0.1j)
        self.assertLess(sparse.linalg.norm(matrix - matrix.getH()), 1e-13)
        self.assertLess(particle_hole_residual(matrix), 1e-13)

    def test_complex_hermitian_normal_matrix_and_complex_pairing(self):
        rng = np.random.default_rng(20261128)
        raw_h = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        h = (raw_h + raw_h.conj().T) / 2.0
        raw_delta = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        delta = (raw_delta - raw_delta.T) / 2.0
        matrix = bdg_hamiltonian(h, delta, chemical_potential=0.17)
        self.assertLess(sparse.linalg.norm(matrix - matrix.getH()), 1e-12)
        self.assertLess(particle_hole_residual(matrix), 1e-12)

    def test_chemical_potential_is_applied_once(self):
        h = sparse.csr_matrix([[0.0, -1.0], [-1.0, 0.0]])
        delta = sparse.csr_matrix([[0.0, 0.2], [-0.2, 0.0]])
        result = bdg_hamiltonian(h, delta, chemical_potential=0.5).toarray()
        np.testing.assert_allclose(result[:2, :2], [[-0.5, -1.0], [-1.0, -0.5]])

    def test_rejects_non_hermitian_normal_matrix(self):
        h = sparse.csr_matrix([[0.0, 1.0], [0.0, 0.0]])
        delta = sparse.csr_matrix((2, 2), dtype=np.complex128)
        with self.assertRaises(BdGError):
            bdg_hamiltonian(h, delta)

    def test_rejects_non_antisymmetric_pairing(self):
        h = sparse.identity(2, format="csr")
        delta = sparse.csr_matrix([[0.0, 1.0], [1.0, 0.0]])
        with self.assertRaises(BdGError):
            bdg_hamiltonian(h, delta)

    def test_rejects_nonantisymmetric_pairing_even_at_tiny_scale(self):
        h = sparse.identity(2, format="csr") * 1.0e-15
        delta = sparse.csr_matrix([[0.0, 1.0e-15], [1.0e-15, 0.0]])
        with self.assertRaises(BdGError):
            bdg_hamiltonian(h, delta)

    def test_rejects_nonfinite_values_and_bad_dimensions(self):
        with self.assertRaises(BdGError):
            bdg_hamiltonian(np.eye(2), np.zeros((3, 3)))
        with self.assertRaises(BdGError):
            kitaev_chain_bdg(4, chemical_potential=float("nan"))
        with self.assertRaises(BdGError):
            kitaev_chain_bdg(4, pairing=True)


class KitaevChainBenchmarks(unittest.TestCase):
    def test_bloch_matrix_matches_closed_form_energy(self):
        for k in np.linspace(-np.pi, np.pi, 31):
            matrix = kitaev_bloch_hamiltonian(
                float(k), hopping=1.1, chemical_potential=-0.37, pairing=0.63 + 0.2j
            )
            numeric = np.linalg.eigvalsh(matrix)
            analytic = kitaev_positive_energy(
                float(k), hopping=1.1, chemical_potential=-0.37, pairing=0.63 + 0.2j
            )
            np.testing.assert_allclose(numeric, [-analytic, analytic], atol=1e-12, rtol=1e-12)

    def test_periodic_finite_spectrum_matches_discrete_bloch_spectrum(self):
        n = 18
        t, mu, delta = 1.0, 0.43, 0.72
        matrix = kitaev_chain_bdg(
            n, hopping=t, chemical_potential=mu, pairing=delta, boundary="periodic"
        )
        finite = np.linalg.eigvalsh(matrix.toarray())
        momenta = 2.0 * np.pi * np.arange(n) / n
        bloch = np.sort(
            np.concatenate(
                [np.linalg.eigvalsh(kitaev_bloch_hamiltonian(k, hopping=t, chemical_potential=mu, pairing=delta))
                 for k in momenta]
            )
        )
        np.testing.assert_allclose(finite, bloch, atol=1e-11, rtol=1e-11)

    def test_known_topological_and_trivial_parameter_regions(self):
        self.assertTrue(kitaev_is_topological(hopping=1.0, chemical_potential=0.0, pairing=0.4))
        self.assertTrue(kitaev_is_topological(hopping=-1.0, chemical_potential=1.0, pairing=0.4j))
        self.assertFalse(kitaev_is_topological(hopping=1.0, chemical_potential=2.0, pairing=0.4))
        self.assertFalse(kitaev_is_topological(hopping=1.0, chemical_potential=3.0, pairing=0.4))
        self.assertFalse(kitaev_is_topological(hopping=1.0, chemical_potential=0.0, pairing=0.0))

    def test_exactly_tuned_open_chain_has_two_end_localized_zero_modes(self):
        matrix = kitaev_chain_bdg(24, hopping=1.0, chemical_potential=0.0, pairing=1.0)
        result = majorana_edge_diagnostics(matrix, edge_sites=2, zero_tolerance=1e-10, n_modes=4)
        self.assertEqual(result["near_zero_mode_count"], 2)
        self.assertLess(result["minimum_absolute_energy"], 1e-12)
        for mode in result["modes"][:2]:
            self.assertGreater(mode["total_edge_weight"], 0.999999)

    def test_topological_chain_away_from_exact_tuning_has_end_weight(self):
        matrix = kitaev_chain_bdg(40, hopping=1.0, chemical_potential=0.3, pairing=0.6)
        result = majorana_edge_diagnostics(matrix, edge_sites=3, zero_tolerance=1e-7, n_modes=4)
        self.assertEqual(result["near_zero_mode_count"], 2)
        self.assertGreater(result["minimum_absolute_energy"], 0.0)
        for mode in result["modes"][:2]:
            self.assertGreater(mode["total_edge_weight"], 0.95)

    def test_sparse_eigensolver_path_on_larger_finite_chain(self):
        matrix = kitaev_chain_bdg(260, hopping=1.0, chemical_potential=0.3, pairing=0.6)
        result = majorana_edge_diagnostics(matrix, edge_sites=4, n_modes=4)
        self.assertEqual(result["bdg_dimension"], 520)
        self.assertEqual(result["near_zero_mode_count"], 2)
        self.assertGreater(result["modes"][0]["total_edge_weight"], 0.95)

    def test_trivial_open_chain_has_no_zero_modes(self):
        matrix = kitaev_chain_bdg(24, hopping=1.0, chemical_potential=3.0, pairing=0.5)
        result = majorana_edge_diagnostics(matrix, edge_sites=2, zero_tolerance=1e-8, n_modes=4)
        self.assertEqual(result["near_zero_mode_count"], 0)
        self.assertGreater(result["minimum_absolute_energy"], 0.5)

    def test_edge_diagnostic_rejects_matrix_without_particle_hole_symmetry(self):
        bad = sparse.diags(np.arange(8, dtype=float), format="csr")
        with self.assertRaises(BdGError):
            majorana_edge_diagnostics(bad, edge_sites=1)

    def test_rejects_invalid_edge_diagnostic_request(self):
        with self.assertRaises(BdGError):
            majorana_edge_diagnostics(kitaev_chain_bdg(4), edge_sites=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class SpinfulPairingTests(unittest.TestCase):
    """Fermionic pairing constraints in the site-major spinful basis."""

    def setUp(self):
        from qalc_basis import spinful_basis
        self.basis = spinful_basis(2)

    def test_nambu_basis_maps_spinful_site_basis_dimension(self):
        from qalc_basis import orbital_spin_basis
        electron_basis = orbital_spin_basis(3, ("s", "p"))
        nambu = NambuBasis.from_site_basis(electron_basis)
        self.assertEqual(nambu.n_states, electron_basis.dimension)
        self.assertEqual(nambu.dimension, 2 * electron_basis.dimension)
        self.assertEqual(nambu.hole_index(electron_basis.index(2, "p|down")),
                         electron_basis.dimension + electron_basis.index(2, "p|down"))

    def test_onsite_spin_singlet_is_antisymmetric_and_has_expected_block(self):
        from qalc_bdg import onsite_spin_singlet_pairing
        delta = onsite_spin_singlet_pairing(self.basis, 0.3 + 0.2j)
        self.assertLess(sparse.linalg.norm(delta + delta.transpose()), 1e-14)
        np.testing.assert_allclose(
            delta.toarray()[:2, :2],
            [[0.0, 0.3 + 0.2j], [-0.3 - 0.2j, 0.0]],
            atol=1e-14,
        )
        self.assertEqual(delta.nnz, 4)

    def test_site_dependent_singlet_amplitudes_and_orbital_spin_pairs(self):
        from qalc_basis import orbital_spin_basis
        from qalc_bdg import onsite_spin_singlet_pairing
        basis = orbital_spin_basis(2, ("s", "p"))
        delta = onsite_spin_singlet_pairing(basis, [0.2, 0.7]).toarray()
        self.assertLess(np.linalg.norm(delta + delta.T), 1e-14)
        self.assertAlmostEqual(delta[basis.index(0, "s|up"), basis.index(0, "s|down")], 0.2)
        self.assertAlmostEqual(delta[basis.index(0, "p|up"), basis.index(0, "p|down")], 0.2)
        self.assertAlmostEqual(delta[basis.index(1, "s|up"), basis.index(1, "s|down")], 0.7)
        self.assertEqual(delta[basis.index(0, "s|up"), basis.index(0, "p|down")], 0.0)

    def test_bond_singlet_is_spin_antisymmetric_and_spatially_even(self):
        from qalc_bdg import bond_spin_singlet_pairing
        delta = bond_spin_singlet_pairing(self.basis, [(0, 1)], 0.4 - 0.1j).toarray()
        self.assertLess(np.linalg.norm(delta + delta.T), 1e-14)
        # The same singlet amplitude occurs for the reversed spatial bond.
        self.assertAlmostEqual(delta[0, 3], 0.4 - 0.1j)
        self.assertAlmostEqual(delta[2, 1], 0.4 - 0.1j)
        self.assertAlmostEqual(delta[1, 2], -0.4 + 0.1j)
        self.assertAlmostEqual(delta[3, 0], -0.4 + 0.1j)

    def test_bond_triplet_has_symmetric_spin_matrix_and_odd_bond_parity(self):
        from qalc_bdg import bond_spin_triplet_pairing
        for direction in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1 + 0.2j, -0.3j, 0.7)):
            delta = bond_spin_triplet_pairing(
                self.basis, [(0, 1)], 0.25 + 0.1j, d_vector=direction
            )
            self.assertLess(sparse.linalg.norm(delta + delta.transpose()), 1e-13)
            self.assertGreater(sparse.linalg.norm(delta), 0.0)

    def test_pairing_builders_reject_missing_spin_pairs_and_bad_bonds(self):
        from qalc_basis import SiteBasis
        from qalc_bdg import (
            bond_spin_singlet_pairing,
            bond_spin_triplet_pairing,
            onsite_spin_singlet_pairing,
        )
        with self.assertRaises(BdGError):
            onsite_spin_singlet_pairing(SiteBasis(2), 0.2)
        for builder in (bond_spin_singlet_pairing, bond_spin_triplet_pairing):
            with self.assertRaises(BdGError):
                builder(self.basis, [(0, 0)], 0.2)
            with self.assertRaises(BdGError):
                builder(self.basis, [(0, 1), (1, 0)], 0.2)
            with self.assertRaises(BdGError):
                builder(self.basis, [(0, 3)], 0.2)
        with self.assertRaises(BdGError):
            bond_spin_triplet_pairing(self.basis, [(0, 1)], 0.2, d_vector=(0, 0))

    def test_spinful_bdg_assembly_and_p_h_symmetry(self):
        from qalc_bdg import onsite_spin_singlet_pairing, site_basis_bdg_hamiltonian
        normal = sparse.csr_matrix(
            [[-0.6, 0, -1, 0], [0, -0.6, 0, -1], [-1, 0, -0.6, 0], [0, -1, 0, -0.6]],
            dtype=np.complex128,
        )
        pairing = onsite_spin_singlet_pairing(self.basis, [0.2, 0.3])
        matrix = site_basis_bdg_hamiltonian(self.basis, normal, pairing, chemical_potential=0.1)
        self.assertEqual(matrix.shape, (8, 8))
        self.assertLess(sparse.linalg.norm(matrix - matrix.getH()), 1e-13)
        self.assertLess(particle_hole_residual(matrix), 1e-13)

    def test_isolated_singlet_site_has_analytic_double_degenerate_spectrum(self):
        from qalc_basis import spinful_basis
        from qalc_bdg import onsite_spin_singlet_pairing, site_basis_bdg_hamiltonian
        basis = spinful_basis(1)
        xi, delta = -0.6, 0.8
        normal = xi * sparse.identity(2, format="csr", dtype=np.complex128)
        pairing = onsite_spin_singlet_pairing(basis, delta)
        matrix = site_basis_bdg_hamiltonian(basis, normal, pairing)
        expected = np.asarray([-1.0, -1.0, 1.0, 1.0])
        np.testing.assert_allclose(np.linalg.eigvalsh(matrix.toarray()), expected, atol=1e-13)

    def test_singlet_preserves_time_reversal_and_real_triplet_breaks_it(self):
        from qalc_bdg import (
            bdg_time_reversal_residual,
            bdg_time_reversal_unitary,
            bond_spin_triplet_pairing,
            onsite_spin_singlet_pairing,
            site_basis_bdg_hamiltonian,
        )
        normal = np.kron(np.asarray([[0.0, -1.0], [-1.0, 0.0]]), np.eye(2))
        unitary = bdg_time_reversal_unitary(self.basis)
        identity = sparse.identity(unitary.shape[0], format="csr", dtype=np.complex128)
        self.assertLess(sparse.linalg.norm(unitary @ unitary.conjugate() + identity), 1e-13)
        singlet = site_basis_bdg_hamiltonian(
            self.basis, normal, onsite_spin_singlet_pairing(self.basis, 0.35)
        )
        self.assertLess(bdg_time_reversal_residual(singlet, unitary), 1e-13)
        triplet = site_basis_bdg_hamiltonian(
            self.basis, normal,
            bond_spin_triplet_pairing(self.basis, [(0, 1)], 0.35, d_vector=(1, 0, 0)),
        )
        self.assertGreater(bdg_time_reversal_residual(triplet, unitary), 1e-3)

    def test_imaginary_triplet_d_vector_is_time_reversal_invariant(self):
        from qalc_bdg import (
            bdg_time_reversal_residual,
            bdg_time_reversal_unitary,
            bond_spin_triplet_pairing,
            site_basis_bdg_hamiltonian,
        )
        normal = np.kron(np.asarray([[0.0, -1.0], [-1.0, 0.0]]), np.eye(2))
        pairing = bond_spin_triplet_pairing(
            self.basis, [(0, 1)], 0.35, d_vector=(1j, 0, 0)
        )
        matrix = site_basis_bdg_hamiltonian(self.basis, normal, pairing)
        self.assertLess(
            bdg_time_reversal_residual(matrix, bdg_time_reversal_unitary(self.basis)),
            1e-13,
        )

    def test_basis_bdg_wrapper_rejects_dimension_mismatch(self):
        from qalc_bdg import onsite_spin_singlet_pairing, site_basis_bdg_hamiltonian
        delta = onsite_spin_singlet_pairing(self.basis, 0.2)
        with self.assertRaises(BdGError):
            site_basis_bdg_hamiltonian(self.basis, sparse.identity(3), delta)
