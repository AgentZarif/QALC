"""Tests for QALC's composable sparse Hamiltonian interface."""

from __future__ import annotations

import unittest

import numpy as np
from scipy import sparse

from solvers import periodic_chain_reference_spectrum, periodic_chain_system
from qalc_hamiltonian import (
    EigenResult,
    Hamiltonian,
    HamiltonianError,
    HamiltonianTerm,
)


class HamiltonianCompositionTests(unittest.TestCase):
    def test_terms_compose_into_sparse_hermitian_matrix(self) -> None:
        onsite = HamiltonianTerm("onsite", np.diag([1.0, 2.0, 3.0]))
        hopping = HamiltonianTerm(
            "hopping",
            np.array([[0, 1j, 0], [-1j, 0, 2], [0, 2, 0]], dtype=complex),
        )
        model = Hamiltonian(3, [onsite, hopping], name="three-state model")
        actual = model.assemble()
        expected = np.diag([1.0, 2.0, 3.0]).astype(complex) + hopping.matrix.toarray()
        self.assertTrue(sparse.isspmatrix_csr(actual))
        np.testing.assert_allclose(actual.toarray(), expected)
        self.assertEqual(model.validate().status, "VALID")
        self.assertEqual(model.validate().term_count, 2)

    def test_coefficient_is_applied_without_mutating_term(self) -> None:
        base = HamiltonianTerm("base", [[0, 1], [1, 0]])
        model = Hamiltonian(2).add_term(base).add_term(HamiltonianTerm("scaled", base.matrix, 2.0))
        np.testing.assert_allclose(model.assemble().toarray(), [[0, 3], [3, 0]])
        np.testing.assert_allclose(base.matrix.toarray(), [[0, 1], [1, 0]])

    def test_relative_hermiticity_residual_is_invariant_under_uniform_scaling(self) -> None:
        matrix = np.array(
            [[1.0, 2.0 + 3.0e-4j], [2.0, 4.0]],
            dtype=np.complex128,
        )
        residuals = []
        reports = []
        for scale in (1.0e-120, 1.0, 1.0e120):
            report = Hamiltonian.from_matrix(scale * matrix).validate(
                tolerance=1.0e-5,
                require_hermitian=True,
            )
            reports.append(report)
            residuals.append(report.hermiticity_residual)

        np.testing.assert_allclose(residuals, [residuals[1]] * 3, rtol=1e-12, atol=1e-15)
        self.assertTrue(all(not report.valid for report in reports))
        self.assertTrue(all(any("not Hermitian" in error for error in report.errors) for report in reports))

    def test_zero_hamiltonian_has_zero_relative_hermiticity_residual(self) -> None:
        report = Hamiltonian(2).validate()
        self.assertTrue(report.valid)
        self.assertEqual(report.hermiticity_residual, 0.0)

    def test_nonhermitian_model_is_representable_but_rejected_by_hermitian_audit(self) -> None:
        model = Hamiltonian.from_matrix([[0, 1], [0, 0]], name="directed coupling")
        report = model.validate()
        self.assertFalse(report.valid)
        self.assertEqual(report.status, "INVALID")
        self.assertGreater(report.hermiticity_residual, 0.0)
        self.assertTrue(model.validate(require_hermitian=False).valid)

    def test_bad_matrix_dimensions_and_nonfinite_values_are_rejected(self) -> None:
        with self.assertRaises(HamiltonianError):
            HamiltonianTerm("bad", np.zeros((2, 3)))
        with self.assertRaises(HamiltonianError):
            HamiltonianTerm("bad", [[0, np.nan], [np.nan, 0]])
        with self.assertRaises(HamiltonianError):
            Hamiltonian(3).add_term(HamiltonianTerm("wrong size", np.eye(2)))

    def test_defensive_copy_prevents_external_matrix_mutation(self) -> None:
        source = np.eye(2)
        term = HamiltonianTerm("identity", source)
        model = Hamiltonian(2, [term])
        source[0, 0] = 99.0
        returned = term.matrix
        returned[1, 1] = 88.0
        np.testing.assert_allclose(model.assemble().toarray(), np.eye(2))

    def test_empty_model_is_a_zero_operator(self) -> None:
        model = Hamiltonian(3)
        self.assertEqual(model.assemble().nnz, 0)
        self.assertTrue(model.validate().valid)

    def test_duplicate_sparse_entries_that_overflow_when_combined_are_rejected(self) -> None:
        duplicated = sparse.csr_matrix(
            (
                np.asarray([1.0e308, 1.0e308], dtype=np.complex128),
                np.asarray([0, 0], dtype=np.int32),
                np.asarray([0, 2], dtype=np.int32),
            ),
            shape=(1, 1),
        )
        with np.errstate(over="ignore", invalid="ignore"):
            with self.assertRaisesRegex(HamiltonianError, "after duplicate entries were combined"):
                HamiltonianTerm("overflowing duplicates", duplicated)

    def test_overflow_during_term_assembly_is_rejected(self) -> None:
        model = Hamiltonian(2, [HamiltonianTerm("large", np.eye(2) * 1.0e308, 1.0e308)])
        with np.errstate(over="ignore", invalid="ignore"):
            with self.assertRaises(HamiltonianError):
                model.assemble()

    def test_term_identity_fields_are_read_only(self) -> None:
        term = HamiltonianTerm("fixed", np.eye(2))
        with self.assertRaises(AttributeError):
            term.coefficient = 3.0  # type: ignore[misc]
        with self.assertRaises(AttributeError):
            term.name = "changed"  # type: ignore[misc]


class EigenResultContractTests(unittest.TestCase):
    """Public eigen-result records reject inconsistent or non-finite diagnostics."""

    @staticmethod
    def _valid_result() -> EigenResult:
        return EigenResult(
            eigenvalues=np.asarray([1.0, 2.0]),
            eigenvectors=np.eye(2, dtype=np.complex128),
            residuals=np.asarray([0.0, 1.0e-12]),
            orthogonality_residual=0.0,
            method="dense_eigh",
            generalized=False,
        )

    def test_valid_result_is_consistent_and_immutable(self) -> None:
        result = self._valid_result()
        self.assertEqual(result.eigenvalues.shape, (2,))
        self.assertEqual(result.eigenvectors.shape, (2, 2))
        self.assertEqual(result.residuals.shape, (2,))
        with self.assertRaises(ValueError):
            result.eigenvalues[0] = 99.0

    def test_rejects_complex_eigenvalues_and_residuals(self) -> None:
        with self.assertRaisesRegex(HamiltonianError, "eigenvalues must be real"):
            EigenResult([1.0 + 0.1j], [[1.0]], [0.0], 0.0, "dense_eigh", False)
        with self.assertRaisesRegex(HamiltonianError, "residuals must be real-valued"):
            EigenResult([1.0], [[1.0]], [0.0 + 0.1j], 0.0, "dense_eigh", False)

    def test_rejects_unsorted_eigenvalues(self) -> None:
        with self.assertRaisesRegex(HamiltonianError, "ascending algebraic order"):
            EigenResult([2.0, 1.0], np.eye(2), [0.0, 0.0], 0.0, "dense_eigh", False)

    def test_freezes_warning_metadata(self) -> None:
        warnings = ["sparse metric check passed"]
        result = EigenResult(
            [1.0], [[1.0]], [0.0], 0.0, "dense_eigh", True, warnings=warnings
        )
        warnings.append("later mutation")
        self.assertEqual(result.warnings, ("sparse metric check passed",))

    def test_rejects_eigenvector_column_mismatch(self) -> None:
        with self.assertRaisesRegex(HamiltonianError, "one column per eigenvalue"):
            EigenResult([1.0, 2.0], np.ones((2, 1)), [0.0, 0.0], 0.0, "dense_eigh", False)

    def test_rejects_residual_count_mismatch(self) -> None:
        with self.assertRaisesRegex(HamiltonianError, "one value per eigenvalue"):
            EigenResult([1.0, 2.0], np.eye(2), [0.0], 0.0, "dense_eigh", False)

    def test_rejects_nonfinite_eigenpair_arrays(self) -> None:
        invalid_cases = (
            ([1.0, np.nan], np.eye(2), [0.0, 0.0]),
            ([1.0, 2.0], [[1.0, np.inf], [0.0, 1.0]], [0.0, 0.0]),
            ([1.0, 2.0], np.eye(2), [0.0, np.nan]),
        )
        for values, vectors, residuals in invalid_cases:
            with self.subTest(values=values, vectors=vectors, residuals=residuals):
                with self.assertRaisesRegex(HamiltonianError, "finite"):
                    EigenResult(values, vectors, residuals, 0.0, "dense_eigh", False)

    def test_rejects_negative_residuals_and_invalid_orthogonality(self) -> None:
        with self.assertRaisesRegex(HamiltonianError, "residuals must be non-negative"):
            EigenResult([1.0], [[1.0]], [-1.0e-8], 0.0, "dense_eigh", False)
        for value in (-1.0, np.nan, np.inf, True):
            with self.subTest(orthogonality_residual=value):
                with self.assertRaisesRegex(HamiltonianError, "orthogonality residual"):
                    EigenResult([1.0], [[1.0]], [0.0], value, "dense_eigh", False)

    def test_rejects_empty_method_and_non_boolean_generalized_flag(self) -> None:
        with self.assertRaisesRegex(HamiltonianError, "method"):
            EigenResult([1.0], [[1.0]], [0.0], 0.0, " ", False)
        with self.assertRaisesRegex(HamiltonianError, "generalized"):
            EigenResult([1.0], [[1.0]], [0.0], 0.0, "dense_eigh", 1)


class RelativeEigenpairResidualTests(unittest.TestCase):
    def test_residual_is_invariant_under_uniform_hamiltonian_metric_rescaling(self) -> None:
        from qalc_hamiltonian import _relative_generalized_residual

        expected = abs(1.0 - 0.9) / (1.0 + 0.9)
        for scale in (1.0e-120, 1.0, 1.0e120):
            with self.subTest(scale=scale):
                residual = _relative_generalized_residual(
                    np.asarray([scale, 0.0], dtype=np.complex128),
                    0.9,
                    np.asarray([scale, 0.0], dtype=np.complex128),
                )
                self.assertAlmostEqual(residual, expected, places=14)

    def test_zero_residual_vectors_return_zero_without_division_by_zero(self) -> None:
        from qalc_hamiltonian import _relative_generalized_residual

        residual = _relative_generalized_residual(
            np.zeros(3, dtype=np.complex128),
            0.0,
            np.zeros(3, dtype=np.complex128),
        )
        self.assertEqual(residual, 0.0)


class GeneralizedEigenproblemTests(unittest.TestCase):
    def test_generalized_dense_eigenpairs_solve_hc_equals_esc(self) -> None:
        h = np.diag([2.0, 8.0, 15.0])
        s = np.diag([2.0, 2.0, 3.0])
        model = Hamiltonian.from_matrix(h, overlap=s, name="nonorthogonal diagonal example")
        audit = model.validate()
        self.assertTrue(audit.valid, audit.to_dict())
        self.assertAlmostEqual(audit.overlap_min_eigenvalue or 0.0, 2.0)
        result = model.eigenpairs(k=3)
        np.testing.assert_allclose(result.eigenvalues, [1.0, 4.0, 5.0], atol=1e-12)
        self.assertTrue(result.generalized)
        self.assertEqual(result.method, "dense_eigh")
        self.assertLess(float(np.max(result.residuals)), 1e-12)
        self.assertLess(result.orthogonality_residual, 1e-12)
        gram = result.eigenvectors.conj().T @ s @ result.eigenvectors
        np.testing.assert_allclose(gram, np.eye(3), atol=1e-12)

    def test_sparse_eigsh_returns_lowest_eigenpairs_with_small_residual(self) -> None:
        diagonal = np.arange(1.0, 21.0)
        model = Hamiltonian.from_matrix(sparse.diags(diagonal, format="csr"))
        result = model.eigenpairs(k=4)
        np.testing.assert_allclose(result.eigenvalues, [1.0, 2.0, 3.0, 4.0], atol=1e-9)
        self.assertEqual(result.method, "sparse_eigsh")
        self.assertLess(float(np.max(result.residuals)), 1e-9)
        self.assertLess(result.orthogonality_residual, 1e-9)

    def test_generalized_problem_matches_independent_overlap_whitening(self) -> None:
        rng = np.random.default_rng(20261128)
        raw_h = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        h = 0.5 * (raw_h + raw_h.conj().T)
        raw_s = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        s = raw_s.conj().T @ raw_s + 2.0 * np.eye(8)

        # Independent reference: transform H c = E S c using S^(-1/2).
        overlap_values, overlap_vectors = np.linalg.eigh(s)
        inverse_sqrt = (overlap_vectors * (1.0 / np.sqrt(overlap_values))) @ overlap_vectors.conj().T
        whitened_h = inverse_sqrt @ h @ inverse_sqrt
        reference = np.linalg.eigvalsh(whitened_h)

        result = Hamiltonian.from_matrix(h, overlap=s).eigenpairs(k=8)
        np.testing.assert_allclose(result.eigenvalues, reference, atol=2e-11, rtol=2e-11)
        self.assertLess(float(np.max(result.residuals)), 1e-12)
        self.assertLess(result.orthogonality_residual, 1e-12)

    def test_sparse_generalized_eigsh_uses_overlap_metric(self) -> None:
        energies = np.linspace(-4.0, 8.0, 64)
        overlaps = np.linspace(0.7, 2.0, 64)
        h = sparse.diags(energies, format="csr")
        s = sparse.diags(overlaps, format="csr")
        model = Hamiltonian.from_matrix(h, overlap=s)
        result = model.eigenpairs(k=5, which="SA")
        reference = np.sort(energies / overlaps)[:5]
        np.testing.assert_allclose(result.eigenvalues, reference, atol=2e-9, rtol=2e-9)
        self.assertEqual(result.method, "sparse_eigsh")
        self.assertLess(float(np.max(result.residuals)), 1e-9)
        self.assertLess(result.orthogonality_residual, 1e-9)

    def test_shift_invert_finds_eigenvalues_near_target(self) -> None:
        diagonal = np.array([-8.0, -3.0, -0.5, 0.25, 2.0, 9.0])
        model = Hamiltonian.from_matrix(sparse.diags(diagonal, format="csr"))
        result = model.eigenpairs(k=2, sigma=0.0)
        np.testing.assert_allclose(result.eigenvalues, [-0.5, 0.25], atol=1e-9)
        self.assertEqual(result.method, "sparse_eigsh_shift_invert")

    def test_indefinite_overlap_is_reported_invalid(self) -> None:
        model = Hamiltonian.from_matrix(np.eye(2), overlap=np.diag([1.0, -0.1]))
        report = model.validate()
        self.assertFalse(report.valid)
        self.assertIn("positive definite", " ".join(report.errors))
        with self.assertRaises(HamiltonianError):
            model.eigenpairs(k=2)

    def test_dense_fallback_cap_prevents_unplanned_full_diagonalization(self) -> None:
        model = Hamiltonian.from_matrix(sparse.diags(np.arange(1.0, 12.0), format="csr"))
        with self.assertRaises(HamiltonianError):
            model.eigenpairs(k=10, dense_limit=5)

    def test_dense_overlap_positive_definiteness_threshold_is_scale_relative(self) -> None:
        scale = 1.0e-14
        h = scale * np.diag([2.0, 4.0, 6.0])
        overlap = scale * np.eye(3)
        model = Hamiltonian.from_matrix(h, overlap=overlap)

        audit = model.validate()
        self.assertTrue(audit.valid, audit.to_dict())
        self.assertAlmostEqual(audit.overlap_min_eigenvalue or 0.0, scale, delta=1.0e-26)
        result = model.eigenpairs(k=3)
        np.testing.assert_allclose(result.eigenvalues, [2.0, 4.0, 6.0], atol=1.0e-12)

        indefinite = Hamiltonian.from_matrix(
            np.eye(2),
            overlap=scale * np.diag([1.0, -0.1]),
        )
        self.assertFalse(indefinite.validate().valid)

    def test_dense_overlap_validation_rejects_nonfinite_rescaled_minimum(self) -> None:
        scale = np.finfo(np.float64).max
        overlap = np.asarray([[-scale, -scale], [-scale, -scale]], dtype=np.float64)
        model = Hamiltonian.from_matrix(np.eye(2), overlap=overlap)
        audit = model.validate()
        self.assertFalse(audit.valid)
        self.assertTrue(any("non-finite minimum eigenvalue" in error for error in audit.errors))

    def test_sparse_overlap_positive_definiteness_threshold_is_scale_relative(self) -> None:
        scale = 1.0e-14
        overlap = scale * sparse.identity(257, format="csr")
        model = Hamiltonian.from_matrix(overlap, overlap=overlap)

        audit = model.validate(check_overlap_positive_definite=True)
        self.assertTrue(audit.valid, audit.to_dict())
        self.assertAlmostEqual(
            audit.overlap_min_eigenvalue or 0.0,
            scale,
            delta=1.0e-25,
        )

    def test_large_overlap_validation_can_estimate_positive_definiteness(self) -> None:
        overlap = sparse.identity(257, format="csr")
        model = Hamiltonian.from_matrix(sparse.identity(257, format="csr"), overlap=overlap)

        structural_audit = model.validate()
        self.assertTrue(structural_audit.valid)
        self.assertIsNone(structural_audit.overlap_min_eigenvalue)
        self.assertTrue(
            any("not established" in warning for warning in structural_audit.warnings)
        )

        numerical_audit = model.validate(check_overlap_positive_definite=True)
        self.assertTrue(numerical_audit.valid, numerical_audit.to_dict())
        self.assertAlmostEqual(numerical_audit.overlap_min_eigenvalue or 0.0, 1.0, places=10)
        self.assertTrue(
            any("numerical estimate" in warning for warning in numerical_audit.warnings)
        )
        result = model.eigenpairs(k=2)
        self.assertTrue(any("numerical estimate" in warning for warning in result.warnings))

    def test_large_indefinite_overlap_is_rejected_before_sparse_solve(self) -> None:
        diagonal = np.ones(257, dtype=np.float64)
        diagonal[-1] = -0.1
        overlap = sparse.diags(diagonal, format="csr")
        model = Hamiltonian.from_matrix(
            sparse.identity(257, format="csr"),
            overlap=overlap,
        )

        # The cheap structural audit is explicit that it did not check positivity.
        self.assertTrue(model.validate().valid)
        audit = model.validate(check_overlap_positive_definite=True)
        self.assertFalse(audit.valid)
        self.assertTrue(any("not positive definite" in error for error in audit.errors))
        with self.assertRaisesRegex(HamiltonianError, "not positive definite"):
            model.eigenpairs(k=2)

    def test_existing_tight_binding_builder_adapts_to_general_hamiltonian(self) -> None:
        system = periodic_chain_system(10, hopping=0.7, onsite=0.2)
        generic = Hamiltonian.from_matrix(system.H, name="adapted periodic chain")
        result = generic.eigenpairs(k=10)
        reference = periodic_chain_reference_spectrum(10, hopping=0.7, onsite=0.2)
        np.testing.assert_allclose(result.eigenvalues, reference, atol=1e-10)
        self.assertTrue(generic.validate().valid)

    def test_invalid_solver_arguments_are_rejected(self) -> None:
        model = Hamiltonian.from_matrix(np.eye(3))
        with self.assertRaises(ValueError):
            model.eigenpairs(k=0)
        with self.assertRaises(ValueError):
            model.eigenpairs(k=1, which="XX")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "which must be one of"):
            model.eigenpairs(k=1, which=["SA"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            model.eigenpairs(k=1, tolerance=0.0)
        for boolean_tolerance in (True, False):
            with self.subTest(tolerance=boolean_tolerance):
                with self.assertRaisesRegex(ValueError, "real number"):
                    model.eigenpairs(k=1, tolerance=boolean_tolerance)
                with self.assertRaisesRegex(ValueError, "real number"):
                    model.validate(tolerance=boolean_tolerance)
        with self.assertRaisesRegex(ValueError, "sigma must be a finite real number"):
            model.eigenpairs(k=1, sigma=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
