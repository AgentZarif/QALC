"""Tests for QALC site/internal basis indexing and block operators."""

from __future__ import annotations

import unittest

import numpy as np
from scipy import sparse

from qalc_basis import BasisError, SiteBasis, orbital_spin_basis, spinful_basis, spin_operator
from qalc_modeling import (
    GeometryError,
    block_graph_hamiltonian,
    chain_geometry,
    hopping_block_term,
    onsite_block_term,
)
from qalc_hamiltonian import HamiltonianError


class SiteBasisTests(unittest.TestCase):
    def test_site_major_index_round_trip(self) -> None:
        basis = SiteBasis(3, ("s", "px", "py"))
        self.assertEqual(basis.dimension, 9)
        self.assertEqual(basis.index(2, "py"), 8)
        self.assertEqual(basis.decode(4), (1, "px"))
        self.assertEqual(basis.indices_for_site(1), (3, 4, 5))

    def test_spinful_basis_declares_local_spin_pair(self) -> None:
        basis = spinful_basis(4)
        self.assertEqual(basis.internal_labels, ("up", "down"))
        self.assertEqual(basis.spin_pairs, ((0, 1),))
        self.assertEqual(basis.dimension, 8)

    def test_orbital_spin_basis_has_disjoint_pairs(self) -> None:
        basis = orbital_spin_basis(2, ("s", "px", "py"))
        self.assertEqual(basis.n_internal, 6)
        self.assertEqual(basis.spin_pairs, ((0, 1), (2, 3), (4, 5)))
        self.assertEqual(basis.decode(basis.index(1, "px|down")), (1, "px|down"))

    def test_invalid_basis_definitions_and_indices_are_rejected(self) -> None:
        with self.assertRaises(BasisError):
            SiteBasis(0)
        with self.assertRaises(BasisError):
            SiteBasis(2, "up")
        with self.assertRaises(BasisError):
            SiteBasis(2, ("up", "up"))
        with self.assertRaises(BasisError):
            SiteBasis(2, ("up", "down"), spin_pairs=((0, 0),))
        with self.assertRaises(BasisError):
            SiteBasis(2, ("up", "down"), spin_pairs=((0, 2),))
        with self.assertRaises(BasisError):
            SiteBasis(2, ("up", "down", "other"), spin_pairs=((0, 1), (1, 2)))
        with self.assertRaises(BasisError):
            SiteBasis(2, ("up", "down"), spin_pairs=(1,))
        with self.assertRaises(BasisError):
            SiteBasis(2, ("up", "down")).index(2, "up")
        with self.assertRaises(BasisError):
            SiteBasis(2, ("up", "down")).decode(4)
        with self.assertRaises(BasisError):
            SiteBasis(2, ("up", "down")).internal_index("left")

    def test_orbital_factory_rejects_duplicate_or_empty_labels(self) -> None:
        with self.assertRaises(BasisError):
            orbital_spin_basis(2, "px")
        with self.assertRaises(BasisError):
            orbital_spin_basis(2, ())
        with self.assertRaises(BasisError):
            orbital_spin_basis(2, ("s", "s"))


class SpinOperatorTests(unittest.TestCase):
    def test_spin_operators_are_hermitian_and_obey_su2_algebra(self) -> None:
        basis = spinful_basis(3)
        sx = spin_operator(basis, "x", hbar=1.0)
        sy = spin_operator(basis, "y", hbar=1.0)
        sz = spin_operator(basis, "z", hbar=1.0)
        for operator in (sx, sy, sz):
            self.assertTrue(sparse.isspmatrix_csr(operator))
            self.assertLess(np.linalg.norm((operator - operator.getH()).toarray()), 1e-14)
        commutator = sx @ sy - sy @ sx
        np.testing.assert_allclose(commutator.toarray(), 1j * sz.toarray(), atol=1e-14)

    def test_spin_operator_sums_over_orbitals_without_cross_mixing(self) -> None:
        basis = orbital_spin_basis(1, ("s", "px"))
        sz = spin_operator(basis, "z")
        expected = np.diag([0.5, -0.5, 0.5, -0.5])
        np.testing.assert_allclose(sz.toarray(), expected, atol=1e-14)

    def test_spin_operator_rejects_spinless_basis_and_bad_parameters(self) -> None:
        with self.assertRaises(BasisError):
            spin_operator(SiteBasis(2), "z")
        with self.assertRaises(ValueError):
            spin_operator(spinful_basis(1), "q")
        with self.assertRaises(ValueError):
            spin_operator(spinful_basis(1), ["z"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            spin_operator(spinful_basis(1), "z", hbar=0.0)


class BlockModelBuilderTests(unittest.TestCase):
    def test_onsite_block_is_repeated_at_every_site(self) -> None:
        basis = SiteBasis(2, ("a", "b"))
        block = np.array([[0.0, 0.3], [0.3, 1.0]])
        term = onsite_block_term(basis, block)
        expected = sparse.block_diag((block, block)).toarray()
        np.testing.assert_allclose(term.matrix.toarray(), expected)

    def test_site_dependent_onsite_blocks_are_supported(self) -> None:
        basis = SiteBasis(2, ("a", "b"))
        blocks = np.array([np.diag([0.0, 1.0]), np.diag([2.0, 3.0])])
        term = onsite_block_term(basis, blocks)
        np.testing.assert_allclose(term.matrix.diagonal(), [0.0, 1.0, 2.0, 3.0])

    def test_hopping_block_and_adjoint_are_inserted(self) -> None:
        geometry = chain_geometry(2)
        basis = SiteBasis(2, ("a", "b"))
        block = np.array([[0.0, 1.0 + 2.0j], [0.5j, -0.2]])
        term = hopping_block_term(geometry, basis, block)
        expected = np.zeros((4, 4), dtype=complex)
        expected[:2, 2:] = block
        expected[2:, :2] = block.conj().T
        np.testing.assert_allclose(term.matrix.toarray(), expected)

    def test_edge_dependent_hopping_blocks_are_supported(self) -> None:
        geometry = chain_geometry(3)
        basis = SiteBasis(3, ("left", "right"))
        blocks = np.asarray([np.eye(2), 2.0 * np.eye(2)])
        term = hopping_block_term(geometry, basis, blocks)
        matrix = term.matrix.toarray()
        self.assertAlmostEqual(matrix[0, 2], 1.0)
        self.assertAlmostEqual(matrix[2, 4], 2.0)
        self.assertAlmostEqual(matrix[4, 2], 2.0)

    def test_block_builder_has_expected_spinful_chain_spectrum(self) -> None:
        geometry = chain_geometry(2)
        basis = spinful_basis(2)
        onsite = np.diag([0.2, -0.2])
        hopping = -0.7 * np.eye(2)
        model = block_graph_hamiltonian(
            geometry,
            basis,
            onsite_blocks=onsite,
            hopping_blocks=hopping,
        )
        result = model.eigenpairs(k=4)
        np.testing.assert_allclose(result.eigenvalues, [-0.9, -0.5, 0.5, 0.9], atol=1e-12)
        self.assertTrue(model.validate().valid)

    def test_block_builder_supports_orbital_mixing(self) -> None:
        geometry = chain_geometry(1)
        basis = SiteBasis(1, ("s", "px"))
        onsite = np.array([[0.0, 0.25], [0.25, 1.0]])
        model = block_graph_hamiltonian(geometry, basis, onsite_blocks=onsite)
        expected = np.linalg.eigvalsh(onsite)
        np.testing.assert_allclose(model.eigenpairs(k=2).eigenvalues, expected, atol=1e-13)

    def test_block_model_rejects_geometry_basis_and_shape_mismatches(self) -> None:
        basis = SiteBasis(3, ("a", "b"))
        with self.assertRaises(HamiltonianError):
            block_graph_hamiltonian(chain_geometry(2), basis)
        with self.assertRaises(HamiltonianError):
            onsite_block_term(basis, np.eye(3))
        with self.assertRaises(HamiltonianError):
            hopping_block_term(chain_geometry(3), basis, np.eye(3))
        with self.assertRaises(HamiltonianError):
            hopping_block_term(chain_geometry(2), SiteBasis(3, ("a", "b")), np.eye(2))
        with self.assertRaises(HamiltonianError):
            onsite_block_term(basis, np.full((2, 2), np.nan))


if __name__ == "__main__":
    unittest.main(verbosity=2)
