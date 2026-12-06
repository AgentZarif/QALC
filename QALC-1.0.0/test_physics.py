"""Analytical and gauge-covariance tests for QALC physical operator terms."""

from __future__ import annotations

import unittest

import numpy as np
from scipy import sparse

from qalc_basis import BasisError, SiteBasis, orbital_spin_basis, spinful_basis
from qalc_hamiltonian import HamiltonianError
from qalc_modeling import GraphGeometry, chain_geometry, rectangular_lattice
from qalc_physics import (
    BOHR_MAGNETON_EV_PER_T,
    ELEMENTARY_CHARGE_C,
    HBAR_J_S,
    intrinsic_soc_term,
    peierls_hopping_term,
    rashba_hopping_term,
    symmetric_gauge_vector_potential,
    zeeman_term,
)


class ZeemanTermTests(unittest.TestCase):
    def test_z_field_has_expected_spin_splitting(self) -> None:
        basis = spinful_basis(3)
        term = zeeman_term(basis, (0.0, 0.0, 2.0), g_factor=2.0, bohr_magneton=0.5)
        expected = np.tile([1.0, -1.0], 3)
        np.testing.assert_allclose(term.matrix.diagonal(), expected, atol=1e-14)
        self.assertEqual(term.matrix.shape, (6, 6))

    def test_default_bohr_magneton_has_electron_ev_per_t_units(self) -> None:
        basis = spinful_basis(1)
        term = zeeman_term(basis, (0.0, 0.0, 1.0))
        np.testing.assert_allclose(
            term.matrix.diagonal(),
            [BOHR_MAGNETON_EV_PER_T, -BOHR_MAGNETON_EV_PER_T],
            rtol=1e-13,
            atol=1e-18,
        )

    def test_arbitrary_field_matches_pauli_matrix(self) -> None:
        basis = spinful_basis(1)
        field = np.asarray([0.4, -0.7, 1.2])
        scale = 0.5 * 1.7 * 0.23
        expected = scale * np.array(
            [[field[2], field[0] - 1j * field[1]],
             [field[0] + 1j * field[1], -field[2]]],
            dtype=complex,
        )
        term = zeeman_term(basis, field, g_factor=1.7, bohr_magneton=0.23)
        np.testing.assert_allclose(term.matrix.toarray(), expected, atol=1e-14)
        self.assertLess(sparse.linalg.norm(term.matrix - term.matrix.getH()), 1e-14)

    def test_zeeman_sums_over_orbital_spin_pairs_without_mixing_orbitals(self) -> None:
        basis = orbital_spin_basis(1, ("s", "px"))
        term = zeeman_term(basis, (0.0, 0.0, 1.0), g_factor=2.0, bohr_magneton=0.25)
        np.testing.assert_allclose(term.matrix.diagonal(), [0.25, -0.25, 0.25, -0.25])
        self.assertEqual(term.matrix[0, 3], 0.0)
        self.assertEqual(term.matrix[1, 2], 0.0)

    def test_zeeman_requires_spin_and_valid_field(self) -> None:
        with self.assertRaises(BasisError):
            zeeman_term(SiteBasis(2), (0, 0, 1))
        with self.assertRaises(HamiltonianError):
            zeeman_term(spinful_basis(1), (0, 1))
        with self.assertRaises(HamiltonianError):
            zeeman_term(spinful_basis(1), (0, 0, np.nan))
        with self.assertRaises(HamiltonianError):
            zeeman_term(spinful_basis(1), (0, 0, 1), bohr_magneton=0)


class SpinOrbitTermTests(unittest.TestCase):
    def test_rashba_x_and_y_link_blocks_match_convention(self) -> None:
        basis = spinful_basis(2)
        x_geometry = GraphGeometry([[0.0, 0.0], [2.0, 0.0]], [[0, 1]])
        y_geometry = GraphGeometry([[0.0, 0.0], [0.0, 3.0]], [[0, 1]])
        tx = rashba_hopping_term(x_geometry, basis, 0.3).matrix.toarray()[:2, 2:]
        ty = rashba_hopping_term(y_geometry, basis, 0.3).matrix.toarray()[:2, 2:]
        np.testing.assert_allclose(tx, [[0.0, -0.3], [0.3, 0.0]], atol=1e-14)
        np.testing.assert_allclose(ty, [[0.0, 0.3j], [0.3j, 0.0]], atol=1e-14)

    def test_rashba_is_hermitian_and_time_reversal_invariant(self) -> None:
        geometry = rectangular_lattice((3, 2), spacing=(1.0, 0.7))
        basis = spinful_basis(geometry.n_sites)
        term = rashba_hopping_term(geometry, basis, 0.17)
        h = term.matrix
        self.assertLess(sparse.linalg.norm(h - h.getH()), 1e-13)
        theta_unitary = sparse.kron(
            sparse.identity(geometry.n_sites, format="csr"),
            sparse.csr_matrix([[0.0, 1.0], [-1.0, 0.0]], dtype=complex),
            format="csr",
        )
        transformed = theta_unitary @ h.conjugate() @ theta_unitary.getH()
        self.assertLess(sparse.linalg.norm(transformed - h), 1e-13)

    def test_rashba_requires_planar_geometry_and_spin(self) -> None:
        with self.assertRaises(BasisError):
            rashba_hopping_term(chain_geometry(2), SiteBasis(2), 0.1)
        with self.assertRaises(HamiltonianError):
            rashba_hopping_term(GraphGeometry([[0, 0, 0], [1, 0, 0]], [[0, 1]]), spinful_basis(2), 0.1)

    def test_intrinsic_soc_uses_explicit_oriented_chirality(self) -> None:
        geometry = GraphGeometry([[0, 0], [1, 0], [1, 1]], [[0, 1], [1, 2]])
        basis = spinful_basis(3)
        term = intrinsic_soc_term(geometry, basis, [1, -1], 0.2)
        h = term.matrix.toarray()
        np.testing.assert_allclose(h[0:2, 2:4], np.diag([0.2j, -0.2j]))
        np.testing.assert_allclose(h[2:4, 4:6], np.diag([-0.2j, 0.2j]))
        np.testing.assert_allclose(h, h.conj().T, atol=1e-14)

    def test_intrinsic_soc_preserves_time_reversal_symmetry(self) -> None:
        geometry = rectangular_lattice((3, 2))
        basis = spinful_basis(geometry.n_sites)
        signs = np.where(np.arange(geometry.n_edges) % 2 == 0, 1.0, -1.0)
        h = intrinsic_soc_term(geometry, basis, signs, 0.11).matrix
        theta_unitary = sparse.kron(
            sparse.identity(geometry.n_sites, format="csr"),
            sparse.csr_matrix([[0.0, 1.0], [-1.0, 0.0]], dtype=complex),
            format="csr",
        )
        transformed = theta_unitary @ h.conjugate() @ theta_unitary.getH()
        self.assertLess(sparse.linalg.norm(transformed - h), 1e-13)

    def test_intrinsic_soc_rejects_missing_or_invalid_chirality(self) -> None:
        geometry = chain_geometry(3)
        basis = spinful_basis(3)
        with self.assertRaises(HamiltonianError):
            intrinsic_soc_term(geometry, basis, [1], 0.1)
        with self.assertRaises(HamiltonianError):
            intrinsic_soc_term(geometry, basis, [0, 1], 0.1)
        with self.assertRaises(HamiltonianError):
            intrinsic_soc_term(geometry, basis, [1 + 1j, 1], 0.1)


class PeierlsTermTests(unittest.TestCase):
    def test_zero_vector_potential_reproduces_bare_hopping(self) -> None:
        geometry = chain_geometry(4, spacing=2.0)
        basis = spinful_basis(4)
        bare = np.asarray([[-0.7, 0.0], [0.0, -0.7]], dtype=complex)
        normal = peierls_hopping_term(geometry, basis, bare, lambda r: np.zeros(1), charge=1.0, hbar=1.0)
        expected = __import__("qalc_modeling").hopping_block_term(geometry, basis, bare)
        self.assertLess(sparse.linalg.norm(normal.matrix - expected.matrix), 1e-14)

    def test_constant_vector_potential_gives_analytic_link_phase(self) -> None:
        geometry = GraphGeometry([[0.0], [2.0]], [[0, 1]])
        basis = SiteBasis(2)
        term = peierls_hopping_term(
            geometry, basis, [[1.0]], lambda r: np.asarray([0.3]), charge=2.0, hbar=4.0
        )
        expected = np.exp(-0.3j)
        self.assertAlmostEqual(term.matrix[0, 1].real, expected.real, places=14)
        self.assertAlmostEqual(term.matrix[0, 1].imag, expected.imag, places=14)
        self.assertAlmostEqual(term.matrix[1, 0], term.matrix[0, 1].conjugate(), places=14)

    def test_uniform_field_square_plaquette_has_expected_flux_phase(self) -> None:
        positions = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        edges = [[0, 1], [1, 3], [3, 2], [2, 0]]
        geometry = GraphGeometry(positions, edges)
        basis = SiteBasis(4)
        field = 0.4
        vector_potential = symmetric_gauge_vector_potential((0.0, 0.0, field))
        h = peierls_hopping_term(
            geometry, basis, [[1.0]], vector_potential, charge=1.0, hbar=1.0, quadrature_order=4
        ).matrix
        loop_product = h[0, 1] * h[1, 3] * h[3, 2] * h[2, 0]
        np.testing.assert_allclose(loop_product, np.exp(-1j * field), atol=1e-13)

    def test_si_defaults_reproduce_physical_electron_flux_scale(self) -> None:
        side = 1.0e-9  # metres
        geometry = GraphGeometry(
            [[0.0, 0.0], [side, 0.0], [0.0, side], [side, side]],
            [[0, 1], [1, 3], [3, 2], [2, 0]],
        )
        basis = SiteBasis(4)
        field_tesla = 1.0
        vector_potential = symmetric_gauge_vector_potential((0.0, 0.0, field_tesla))
        h = peierls_hopping_term(
            geometry, basis, [[1.0]], vector_potential, quadrature_order=4
        ).matrix
        loop_product = h[0, 1] * h[1, 3] * h[3, 2] * h[2, 0]
        expected = np.exp(1j * ELEMENTARY_CHARGE_C * field_tesla * side**2 / HBAR_J_S)
        np.testing.assert_allclose(loop_product, expected, atol=2e-13)

    def test_pure_gauge_is_unitarily_equivalent_to_zero_field(self) -> None:
        positions = np.asarray([[0.0, 0.0], [0.8, 0.1], [0.4, 1.2], [1.1, 1.0]])
        edges = [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]
        geometry = GraphGeometry(positions, edges)
        basis = spinful_basis(geometry.n_sites)
        t = -0.6 * np.eye(2)
        q, hbar = 0.7, 1.3

        def chi(r: np.ndarray) -> float:
            x, y = r
            return 0.31 * x * x + 0.17 * x * y - 0.22 * y * y

        def grad_chi(r: np.ndarray) -> np.ndarray:
            x, y = r
            return np.asarray([0.62 * x + 0.17 * y, 0.17 * x - 0.44 * y])

        gauged = peierls_hopping_term(geometry, basis, t, grad_chi, charge=q, hbar=hbar, quadrature_order=3).matrix
        bare = __import__("qalc_modeling").hopping_block_term(geometry, basis, t).matrix
        local_phases = np.repeat(np.exp(1j * q * np.asarray([chi(r) for r in positions]) / hbar), 2)
        unitary = sparse.diags(local_phases, format="csr")
        expected = unitary @ bare @ unitary.getH()
        self.assertLess(sparse.linalg.norm(gauged - expected), 2e-13)

    def test_peierls_rejects_bad_vector_potential_and_parameters(self) -> None:
        geometry = chain_geometry(2)
        basis = SiteBasis(2)
        with self.assertRaises(HamiltonianError):
            peierls_hopping_term(geometry, basis, [[1]], lambda r: [1, 2], charge=1, hbar=1)
        with self.assertRaises(HamiltonianError):
            peierls_hopping_term(geometry, basis, [[1]], lambda r: [np.nan], charge=1, hbar=1)
        with self.assertRaises(HamiltonianError):
            peierls_hopping_term(geometry, basis, [[1]], lambda r: [1 + 1j], charge=1, hbar=1)
        with self.assertRaises(HamiltonianError):
            peierls_hopping_term(geometry, basis, [[1]], lambda r: [0], charge=1, hbar=0)
        with self.assertRaises(HamiltonianError):
            peierls_hopping_term(geometry, basis, [[1]], lambda r: [0], charge=1, hbar=1, quadrature_order=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
