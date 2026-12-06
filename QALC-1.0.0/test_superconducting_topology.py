"""Stage 9 tests for 2D chiral p-wave BdG topology and edge diagnostics."""
from __future__ import annotations

import unittest
import numpy as np
from scipy import sparse

from qalc_bdg import particle_hole_residual
from qalc_superconducting_topology import (
    SuperconductingTopologyError,
    bdg_bott_index,
    bdg_local_chern_marker,
    bdg_subgap_edge_diagnostics,
    chiral_pwave_bloch_hamiltonian,
    chiral_pwave_bulk_topology,
    chiral_pwave_square_lattice,
)


class ChiralPWaveBlochTests(unittest.TestCase):
    def test_bloch_matrix_is_hermitian_and_obeys_momentum_space_phs(self):
        tau_x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        for kx, ky in ((0.2, 1.1), (-2.0, 0.7), (np.pi / 3, -np.pi / 4)):
            h = chiral_pwave_bloch_hamiltonian(kx, ky, chemical_potential=-1.7, pairing=0.4 + 0.2j)
            h_minus = chiral_pwave_bloch_hamiltonian(-kx, -ky, chemical_potential=-1.7, pairing=0.4 + 0.2j)
            self.assertLess(np.linalg.norm(h - h.conj().T), 1e-13)
            self.assertLess(np.linalg.norm(tau_x @ h.conj() @ tau_x + h_minus), 1e-13)

    def test_bloch_spectrum_has_plus_minus_pairing(self):
        for kx, ky in ((0.1, 0.4), (1.2, -2.4), (np.pi, 0.6)):
            energies = np.linalg.eigvalsh(chiral_pwave_bloch_hamiltonian(kx, ky, chemical_potential=-2.3, pairing=0.6))
            np.testing.assert_allclose(energies[0], -energies[1], atol=1e-13)

    def test_clean_phase_regions_match_expected_chern_integers(self):
        expected = {-5.0: 0, -3.0: 1, -2.0: 1, -1.0: 1, 1.0: -1, 2.0: -1, 3.0: -1, 5.0: 0}
        for mu, index in expected.items():
            with self.subTest(mu=mu):
                result = chiral_pwave_bulk_topology(chemical_potential=mu, pairing=0.5, mesh_size=21)
                self.assertEqual(result["chern_number"], index)
                self.assertAlmostEqual(result["raw_chern"], index, places=6)
                self.assertGreater(result["minimum_direct_band_gap"], 0.0)

    def test_global_pairing_phase_does_not_change_chern(self):
        real = chiral_pwave_bulk_topology(chemical_potential=-2.0, pairing=0.5, mesh_size=21)
        imag = chiral_pwave_bulk_topology(chemical_potential=-2.0, pairing=0.5j, mesh_size=21)
        self.assertEqual(real["chern_number"], imag["chern_number"])

    def test_exact_gap_closing_is_detected_even_when_mesh_would_miss_it(self):
        for mu in (-4.0, 0.0, 4.0):
            with self.subTest(mu=mu), self.assertRaisesRegex(SuperconductingTopologyError, "gap closes"):
                chiral_pwave_bulk_topology(chemical_potential=mu, mesh_size=31)

    def test_zero_pairing_does_not_receive_chiral_topology(self):
        with self.assertRaises(SuperconductingTopologyError):
            chiral_pwave_bulk_topology(chemical_potential=-2.0, pairing=0.0)


class ChiralPWaveRealSpaceTests(unittest.TestCase):
    def test_open_and_periodic_matrices_are_hermitian_and_particle_hole_symmetric(self):
        for boundary in ("open", "periodic"):
            model = chiral_pwave_square_lattice(6, 5, chemical_potential=-2.0, boundary=boundary)
            self.assertLess(sparse.linalg.norm(model.hamiltonian - model.hamiltonian.getH()), 1e-12)
            self.assertLess(particle_hole_residual(model.hamiltonian), 1e-12)
            self.assertLess(sparse.linalg.norm(model.pairing_matrix + model.pairing_matrix.transpose()), 1e-12)

    def test_periodic_finite_spectrum_matches_discrete_bloch_spectrum(self):
        nx, ny, mu, t, delta = 6, 5, -2.0, 1.0, 0.5
        model = chiral_pwave_square_lattice(
            nx, ny, hopping=t, chemical_potential=mu, pairing=delta, boundary="periodic"
        )
        finite = np.linalg.eigvalsh(model.hamiltonian.toarray())
        bloch = []
        for kx in 2 * np.pi * np.arange(nx) / nx:
            for ky in 2 * np.pi * np.arange(ny) / ny:
                bloch.extend(np.linalg.eigvalsh(chiral_pwave_bloch_hamiltonian(
                    kx, ky, hopping=t, chemical_potential=mu, pairing=delta
                )))
        np.testing.assert_allclose(finite, np.sort(bloch), atol=2e-12, rtol=2e-12)

    def test_clean_periodic_bott_matches_bloch_fhs_for_topological_and_trivial_cases(self):
        for mu in (-5.0, -2.0, 2.0, 5.0):
            bulk = chiral_pwave_bulk_topology(chemical_potential=mu, mesh_size=21)
            model = chiral_pwave_square_lattice(8, 8, chemical_potential=mu, boundary="periodic")
            bott = bdg_bott_index(model.hamiltonian, model.coordinates, 8, 8)
            self.assertTrue(bott.defined, bott.reason)
            self.assertEqual(bott.index, bulk["chern_number"])

    def test_weak_scalar_disorder_preserves_bott_index_for_seeded_realizations(self):
        observed = []
        for seed in (11, 29, 47):
            model = chiral_pwave_square_lattice(
                8, 8, chemical_potential=-2.0, boundary="periodic",
                disorder_amplitude=0.4, disorder_seed=seed,
            )
            self.assertLess(particle_hole_residual(model.hamiltonian), 1e-12)
            bott = bdg_bott_index(model.hamiltonian, model.coordinates, 8, 8)
            self.assertTrue(bott.defined, bott.reason)
            observed.append(bott.index)
        self.assertEqual(observed, [1, 1, 1])

    def test_disorder_is_reproducible_from_seed(self):
        first = chiral_pwave_square_lattice(5, 6, boundary="periodic", disorder_amplitude=0.3, disorder_seed=123)
        again = chiral_pwave_square_lattice(5, 6, boundary="periodic", disorder_amplitude=0.3, disorder_seed=123)
        other = chiral_pwave_square_lattice(5, 6, boundary="periodic", disorder_amplitude=0.3, disorder_seed=124)
        self.assertEqual(sparse.linalg.norm(first.hamiltonian - again.hamiltonian), 0.0)
        self.assertGreater(sparse.linalg.norm(first.hamiltonian - other.hamiltonian), 0.0)

    def test_open_topological_flake_has_subgap_boundary_localized_states(self):
        bulk = chiral_pwave_bulk_topology(chemical_potential=-2.0, mesh_size=31)
        model = chiral_pwave_square_lattice(8, 8, chemical_potential=-2.0, boundary="open")
        result = bdg_subgap_edge_diagnostics(
            model.hamiltonian, model.coordinates, bulk["minimum_positive_quasiparticle_energy"]
        )
        self.assertGreater(result["in_gap_state_count"], 0)
        self.assertGreater(result["mean_edge_weight"], 0.85)
        self.assertIn("no directionality", result["interpretation"])

    def test_open_trivial_flake_has_no_subgap_edge_states_in_reference_case(self):
        bulk = chiral_pwave_bulk_topology(chemical_potential=-5.0, mesh_size=31)
        model = chiral_pwave_square_lattice(8, 8, chemical_potential=-5.0, boundary="open")
        result = bdg_subgap_edge_diagnostics(
            model.hamiltonian, model.coordinates, bulk["minimum_positive_quasiparticle_energy"]
        )
        self.assertEqual(result["in_gap_state_count"], 0)

    def test_open_flake_local_marker_is_particle_hole_aggregated_and_finite(self):
        model = chiral_pwave_square_lattice(8, 8, chemical_potential=-2.0, boundary="open")
        result = bdg_local_chern_marker(model.hamiltonian, model.coordinates, 8, 8, trim_cells=1)
        self.assertEqual(result["site_marker"].shape, (64,))
        self.assertTrue(np.all(np.isfinite(result["site_marker"])))
        self.assertGreater(result["bulk_average"], 0.5)
        self.assertLess(result["bulk_average"], 1.2)
        self.assertAlmostEqual(result["total_marker"], 0.0, places=8)

    def test_metadata_documents_disorder_and_nambu_convention(self):
        model = chiral_pwave_square_lattice(4, 5, disorder_amplitude=0.2, disorder_seed=8)
        metadata = model.metadata()
        self.assertEqual(metadata["pairing_chirality"], "p_x + i p_y")
        self.assertEqual(metadata["disorder_seed"], 8)
        self.assertIn("particle-first", metadata["nambu_convention"])

    def test_rejects_invalid_dimensions_and_periodic_small_ring(self):
        with self.assertRaises(SuperconductingTopologyError):
            chiral_pwave_square_lattice(1, 4)
        with self.assertRaises(SuperconductingTopologyError):
            chiral_pwave_square_lattice(2, 4, boundary="periodic")

    def test_rejects_negative_disorder_and_bad_seed(self):
        with self.assertRaises(SuperconductingTopologyError):
            chiral_pwave_square_lattice(4, 4, disorder_amplitude=-0.1)
        with self.assertRaises(SuperconductingTopologyError):
            chiral_pwave_square_lattice(4, 4, disorder_seed=1.5)

    def test_edge_diagnostic_rejects_particle_hole_broken_matrix(self):
        bad = sparse.diags(np.arange(32, dtype=float), format="csr")
        coordinates = np.asarray([(x, y) for y in range(4) for x in range(4)], dtype=float)
        with self.assertRaises(SuperconductingTopologyError):
            bdg_subgap_edge_diagnostics(bad, coordinates, 1.0)

    def test_edge_diagnostic_rejects_nonpositive_bulk_gap(self):
        model = chiral_pwave_square_lattice(4, 4)
        with self.assertRaises(SuperconductingTopologyError):
            bdg_subgap_edge_diagnostics(model.hamiltonian, model.coordinates, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
