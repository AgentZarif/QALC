"""Tests for QALC finite graph geometries and simple model construction."""

from __future__ import annotations

import unittest

import numpy as np
from scipy import sparse

from qalc_hamiltonian import HamiltonianError
from qalc_modeling import (
    GeometryError,
    GraphGeometry,
    chain_geometry,
    coordinate_operators,
    graph_hamiltonian,
    hopping_term,
    onsite_term,
    rectangular_lattice,
)


class GraphGeometryTests(unittest.TestCase):
    def test_open_chain_geometry(self) -> None:
        geometry = chain_geometry(5, spacing=0.5)
        self.assertEqual(geometry.n_sites, 5)
        self.assertEqual(geometry.spatial_dimension, 1)
        self.assertEqual(geometry.n_edges, 4)
        np.testing.assert_allclose(geometry.positions[:, 0], np.arange(5) * 0.5)
        np.testing.assert_allclose(geometry.edge_vectors[:, 0], np.full(4, 0.5))

    def test_periodic_chain_adds_boundary_link(self) -> None:
        geometry = chain_geometry(6, periodic=True)
        self.assertEqual(geometry.n_edges, 6)
        edges = {tuple(sorted(map(int, edge))) for edge in geometry.edges}
        self.assertIn((0, 5), edges)

    def test_rectangular_square_lattice_edge_count(self) -> None:
        geometry = rectangular_lattice((3, 4), spacing=(2.0, 0.5))
        self.assertEqual(geometry.n_sites, 12)
        self.assertEqual(geometry.n_edges, (3 - 1) * 4 + 3 * (4 - 1))
        np.testing.assert_allclose(geometry.positions[1], [0.0, 0.5])

    def test_three_dimensional_lattice(self) -> None:
        geometry = rectangular_lattice((2, 2, 2))
        self.assertEqual(geometry.spatial_dimension, 3)
        self.assertEqual(geometry.n_sites, 8)
        self.assertEqual(geometry.n_edges, 12)

    def test_periodic_rectangular_axis(self) -> None:
        geometry = rectangular_lattice((2, 4), periodic=(False, True))
        self.assertEqual(geometry.n_sites, 8)
        self.assertEqual(geometry.n_edges, 4 + 8)

    def test_empty_edge_graph_is_supported(self) -> None:
        geometry = GraphGeometry.from_edges(3, [])
        self.assertEqual(geometry.n_edges, 0)
        self.assertEqual(geometry.edges.shape, (0, 2))
        model = graph_hamiltonian(geometry, onsite=[1.0, 2.0, 3.0])
        np.testing.assert_allclose(model.assemble().diagonal(), [1.0, 2.0, 3.0])

    def test_coordinate_operators_match_embedded_positions(self) -> None:
        geometry = rectangular_lattice((2, 3), spacing=(2.0, 0.25))
        operators = coordinate_operators(geometry)
        self.assertEqual(len(operators), 2)
        self.assertTrue(all(sparse.isspmatrix_csr(operator) for operator in operators))
        np.testing.assert_allclose(operators[0].diagonal(), geometry.positions[:, 0])
        np.testing.assert_allclose(operators[1].diagonal(), geometry.positions[:, 1])

    def test_geometry_properties_are_defensive_copies(self) -> None:
        geometry = chain_geometry(3)
        positions = geometry.positions
        edges = geometry.edges
        positions[:] = 99.0
        edges[:] = 99
        np.testing.assert_allclose(geometry.positions[:, 0], [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(geometry.edges, [[0, 1], [1, 2]])

    def test_reversed_edge_orientation_is_preserved(self) -> None:
        geometry = GraphGeometry.from_edges(2, [(1, 0)], positions=[[0.0], [1.0]])
        np.testing.assert_array_equal(geometry.edges, [[1, 0]])
        np.testing.assert_allclose(geometry.edge_vectors, [[-1.0]])

    def test_duplicate_undirected_edges_are_rejected(self) -> None:
        with self.assertRaises(GeometryError):
            GraphGeometry.from_edges(2, [(0, 1), (1, 0)])

    def test_invalid_graph_and_lattice_inputs_are_rejected(self) -> None:
        with self.assertRaises(GeometryError):
            GraphGeometry([[0.0], [np.nan]], [])
        with self.assertRaises(GeometryError):
            GraphGeometry(np.array([[0.0 + 1.0j], [1.0 + 0.0j]]), [])
        with self.assertRaises(GeometryError):
            GraphGeometry.from_edges(2, [(0, 2)])
        with self.assertRaises(GeometryError):
            rectangular_lattice((3, 0))
        with self.assertRaises(GeometryError):
            rectangular_lattice((2,), periodic=True)
        with self.assertRaises(GeometryError):
            rectangular_lattice((2, 2), spacing=(1.0,))
        with self.assertRaises(GeometryError):
            rectangular_lattice((2, 2), periodic=(True,))


class GraphHamiltonianTests(unittest.TestCase):
    def test_open_chain_spectrum_matches_analytic_result(self) -> None:
        n_sites = 9
        hopping = 0.73
        onsite = -0.2
        geometry = chain_geometry(n_sites)
        model = graph_hamiltonian(geometry, onsite=onsite, hopping=-hopping)
        computed = model.eigenpairs(k=n_sites).eigenvalues
        k = np.arange(1, n_sites + 1)
        expected = np.sort(onsite - 2.0 * hopping * np.cos(k * np.pi / (n_sites + 1)))
        np.testing.assert_allclose(computed, expected, atol=2e-12, rtol=2e-12)

    def test_open_square_lattice_spectrum_is_sum_of_1d_modes(self) -> None:
        nx, ny = 3, 4
        hopping = 0.61
        onsite = 0.17
        geometry = rectangular_lattice((nx, ny))
        model = graph_hamiltonian(geometry, onsite=onsite, hopping=-hopping)
        computed = model.eigenpairs(k=nx * ny).eigenvalues
        ex = onsite - 2.0 * hopping * np.cos(np.arange(1, nx + 1) * np.pi / (nx + 1))
        ey = -2.0 * hopping * np.cos(np.arange(1, ny + 1) * np.pi / (ny + 1))
        expected = np.sort((ex[:, None] + ey[None, :]).ravel())
        np.testing.assert_allclose(computed, expected, atol=3e-12, rtol=3e-12)

    def test_periodic_chain_spectrum_matches_analytic_result(self) -> None:
        n_sites = 7
        hopping = 0.4
        model = graph_hamiltonian(chain_geometry(n_sites, periodic=True), hopping=-hopping)
        result = model.eigenpairs(k=n_sites)
        expected = np.sort(-2.0 * hopping * np.cos(2.0 * np.pi * np.arange(n_sites) / n_sites))
        np.testing.assert_allclose(result.eigenvalues, expected, atol=2e-12, rtol=2e-12)

    def test_complex_link_amplitudes_are_hermitian(self) -> None:
        geometry = chain_geometry(4)
        amplitudes = np.array([-1.0, -1.0j, 0.5 + 0.25j])
        term = hopping_term(geometry, amplitudes)
        matrix = term.matrix
        self.assertLess(np.linalg.norm((matrix - matrix.getH()).toarray()), 1e-14)
        self.assertEqual(matrix.nnz, 6)
        model = graph_hamiltonian(geometry, hopping=amplitudes)
        self.assertTrue(model.validate().valid)

    def test_per_site_onsite_values_are_applied(self) -> None:
        model = graph_hamiltonian(chain_geometry(4), onsite=[0.0, 0.1, 0.2, 0.3], hopping=0.0)
        np.testing.assert_allclose(model.assemble().diagonal(), [0.0, 0.1, 0.2, 0.3])

    def test_hopping_amplitude_count_must_match_edges(self) -> None:
        with self.assertRaises(HamiltonianError):
            hopping_term(chain_geometry(4), [1.0, 2.0])

    def test_nonfinite_model_terms_are_rejected(self) -> None:
        with self.assertRaises(HamiltonianError):
            onsite_term([0.0, np.inf], 2)
        with self.assertRaises(HamiltonianError):
            hopping_term(chain_geometry(3), [1.0, np.nan])

    def test_graph_builder_validates_dimension_and_hermiticity(self) -> None:
        model = graph_hamiltonian(rectangular_lattice((3, 3)), onsite=0.15, hopping=-1.0)
        report = model.validate()
        self.assertTrue(report.valid, report.to_dict())
        self.assertEqual(report.dimension, 9)
        self.assertEqual(report.term_count, 2)
        self.assertTrue(sparse.isspmatrix_csr(model.assemble()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
