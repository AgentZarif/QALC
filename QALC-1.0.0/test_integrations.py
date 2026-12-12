"""Tests for external Hamiltonian import adapters."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from qalc_integrations import (
    IntegrationError,
    Wannier90TB,
    from_external_matrix,
    from_kwant,
    from_pythtb,
    reconstruct_pythtb_model,
    reconstruct_kwant_system,
    reconstruct_wannier90_hr,
    reconstruct_wannier90_tb,
    parse_wannier90_hr,
    parse_wannier90_wsvec,
    parse_wannier90_tb,
    read_wannier90_hr,
    read_wannier90_tb,
    read_wannier90_wsvec,
)


def _minimal_hr() -> str:
    return """Created for QALC test
1
3
1 1 1
0 0 0 1 1 2.0 0.0
1 0 0 1 1 -1.0 0.0
-1 0 0 1 1 -1.0 0.0
"""


class GenericExternalMatrixTests(unittest.TestCase):
    def test_imports_hamiltonian_with_nonorthogonal_overlap(self) -> None:
        h = np.asarray([[1.0, 0.2], [0.2, 2.0]])
        overlap = np.asarray([[1.0, 0.05], [0.05, 1.0]])
        imported = from_external_matrix(
            h,
            provider="external fixture",
            overlap=overlap,
            metadata={
                "energy_unit": "eV",
                "basis_order": ["orbital-a", "orbital-b"],
                "parameters": {"coupling": 0.2},
            },
        )
        self.assertTrue(imported.validation.valid)
        self.assertTrue(imported.hamiltonian.generalized)
        self.assertEqual(imported.metadata["provider"], "external fixture")
        self.assertEqual(imported.metadata["basis_order"], ["orbital-a", "orbital-b"])
        np.testing.assert_allclose(
            imported.hamiltonian.overlap.toarray(),
            overlap,
            atol=1e-14,
        )
        self.assertEqual(imported.hamiltonian.eigenpairs(k=2).eigenvalues.shape, (2,))

    def test_rejects_non_positive_definite_overlap(self) -> None:
        h = np.eye(2)
        overlap = np.asarray([[1.0, 2.0], [2.0, 1.0]])
        with self.assertRaises(IntegrationError):
            from_external_matrix(
                h,
                provider="external fixture",
                overlap=overlap,
            )

    def test_rejects_missing_or_conflicting_provider(self) -> None:
        with self.assertRaises(IntegrationError):
            from_external_matrix(np.eye(2), provider=" ")
        with self.assertRaises(IntegrationError):
            from_external_matrix(
                np.eye(2),
                provider="source A",
                metadata={"provider": "source B"},
            )


class Wannier90ParserTests(unittest.TestCase):
    def test_parses_minimal_one_orbital_model_and_bloch_dispersion(self) -> None:
        model = parse_wannier90_hr(_minimal_hr())
        self.assertEqual(model.num_wann, 1)
        self.assertEqual(model.nrpts, 3)
        for kx in (0.0, 0.125, 0.25, 0.5):
            actual = model.bloch_hamiltonian([kx, 0.0, 0.0])[0, 0]
            expected = 2.0 - 2.0 * np.cos(2.0 * np.pi * kx)
            self.assertAlmostEqual(actual.real, expected, places=12)
            self.assertAlmostEqual(actual.imag, 0.0, places=12)

    def test_degeneracy_weights_are_applied_once(self) -> None:
        text = """Created for QALC test
1
3
1 2 2
0 0 0 1 1 2.0 0.0
1 0 0 1 1 -2.0 0.0
-1 0 0 1 1 -2.0 0.0
"""
        model = parse_wannier90_hr(text)
        self.assertAlmostEqual(model.bloch_hamiltonian([0, 0, 0])[0, 0].real, 0.0)
        self.assertAlmostEqual(model.bloch_hamiltonian([0.5, 0, 0])[0, 0].real, 4.0)

    def test_multiorbital_records_preserve_matrix_order(self) -> None:
        text = """Created for QALC test
2
1
1
0 0 0 1 1 1.0 0.0
0 0 0 1 2 0.2 0.3
0 0 0 2 1 0.2 -0.3
0 0 0 2 2 2.0 0.0
"""
        model = parse_wannier90_hr(text)
        matrix = model.bloch_hamiltonian([0, 0, 0])
        np.testing.assert_allclose(
            matrix,
            np.asarray([[1.0, 0.2 + 0.3j], [0.2 - 0.3j, 2.0]]),
            atol=1e-14,
        )

    def test_to_qalc_wraps_and_validates_bloch_matrix(self) -> None:
        model = parse_wannier90_hr(_minimal_hr())
        imported = model.to_qalc([0.125, 0, 0])
        self.assertTrue(imported.validation.valid)
        self.assertEqual(imported.hamiltonian.dimension, 1)
        self.assertEqual(imported.metadata["provider"], "Wannier90")
        self.assertFalse(imported.hamiltonian.generalized)
        self.assertIsNone(imported.hamiltonian.overlap)
        result = imported.hamiltonian.eigenpairs(k=1)
        self.assertAlmostEqual(result.eigenvalues[0], 2.0 - np.sqrt(2.0), places=10)

    def test_reconstructs_real_space_hr_and_evaluates_new_k_points(self) -> None:
        model = parse_wannier90_hr(_minimal_hr())
        imported = model.to_qalc([0.125, 0.0, 0.0])
        self.assertIn("wannier90_hr_hopping_matrices", imported.auxiliary_arrays)
        self.assertEqual(imported.metadata["source_model_snapshot"]["status"], "serialized")

        restored = reconstruct_wannier90_hr(imported)
        for k_point in ([0.0, 0.0, 0.0], [0.125, 0.0, 0.0], [0.31, 0.0, 0.0]):
            np.testing.assert_allclose(
                restored.bloch_hamiltonian(k_point),
                model.bloch_hamiltonian(k_point),
                atol=1e-13,
            )

    def test_read_file_records_source_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "seed_hr.dat"
            path.write_text(_minimal_hr(), encoding="utf-8")
            model = read_wannier90_hr(path)
        self.assertEqual(model.source_path, str(path))

    def test_rejects_incomplete_records(self) -> None:
        text = """Created for QALC test
1
3
1 1 1
0 0 0 1 1 2.0 0.0
1 0 0 1 1 -1.0 0.0
"""
        with self.assertRaises(IntegrationError):
            parse_wannier90_hr(text)


    def test_rejects_excessive_record_allocation_before_matrix_creation(self) -> None:
        with self.assertRaises(IntegrationError):
            parse_wannier90_hr(_minimal_hr(), max_records=2)

    def test_rejects_duplicate_records(self) -> None:
        text = """Created for QALC test
1
1
1
0 0 0 1 1 2.0 0.0
0 0 0 1 1 3.0 0.0
"""
        with self.assertRaises(IntegrationError):
            parse_wannier90_hr(text)

    def test_rejects_bad_degeneracy_and_nonfinite_values(self) -> None:
        bad_degeneracy = _minimal_hr().replace("1 1 1", "1 0 1", 1)
        with self.assertRaises(IntegrationError):
            parse_wannier90_hr(bad_degeneracy)

        nonfinite = _minimal_hr().replace("2.0 0.0", "nan 0.0", 1)
        with self.assertRaises(IntegrationError):
            parse_wannier90_hr(nonfinite)

    @staticmethod
    def _tb_fixture() -> str:
        return """written on 07Dec2026 at 12:00:00
2.0 0.0 0.0
0.0 3.0 0.0
0.0 0.0 4.0
2
1
1
0 0 0
1 1 1.0 0.0
1 2 0.25 -0.1
2 1 0.25 0.1
2 2 2.0 0.0
0 0 0
1 1 0.1 0.0 0.2 0.0 0.3 0.0
1 2 0.01 0.02 0.03 0.04 0.05 0.06
2 1 0.01 -0.02 0.03 -0.04 0.05 -0.06
2 2 0.4 0.0 0.5 0.0 0.6 0.0
"""

    def test_wannier90_tb_parser_preserves_hamiltonian_lattice_and_position_data(self) -> None:
        model = parse_wannier90_tb(self._tb_fixture(), source_path="fixture_tb.dat")
        self.assertEqual(model.hamiltonian.num_wann, 2)
        self.assertEqual(model.hamiltonian.nrpts, 1)
        self.assertEqual(model.source_path, "fixture_tb.dat")
        np.testing.assert_allclose(
            model.lattice_vectors_angstrom,
            np.diag([2.0, 3.0, 4.0]),
            atol=0.0,
        )
        np.testing.assert_allclose(
            model.hamiltonian.hopping_matrices[0],
            np.asarray([[1.0, 0.25 - 0.1j], [0.25 + 0.1j, 2.0]]),
            atol=1e-14,
        )
        np.testing.assert_allclose(
            model.position_matrices_angstrom[0, 0],
            np.asarray([[0.1, 0.01 + 0.02j], [0.01 - 0.02j, 0.4]]),
            atol=1e-14,
        )
        bloch_position = model.position_operator_bloch([0.0, 0.0, 0.0])
        self.assertEqual(bloch_position.shape, (3, 2, 2))
        imported = model.to_qalc([0.0, 0.0, 0.0])
        self.assertTrue(imported.validation.valid)
        self.assertEqual(imported.metadata["source_format"], "seedname_tb.dat")
        restored = reconstruct_wannier90_tb(imported)
        self.assertEqual(restored.hamiltonian.num_wann, model.hamiltonian.num_wann)
        np.testing.assert_allclose(
            restored.hamiltonian.bloch_hamiltonian([0.0, 0.0, 0.0]),
            model.hamiltonian.bloch_hamiltonian([0.0, 0.0, 0.0]),
            atol=1e-13,
        )
        np.testing.assert_allclose(
            restored.position_matrices_angstrom,
            model.position_matrices_angstrom,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            restored.position_operator_bloch([0.13, 0.0, 0.0]),
            model.position_operator_bloch([0.13, 0.0, 0.0]),
            atol=1e-13,
        )
        np.testing.assert_allclose(
            imported.auxiliary_arrays["position_operator_real_space_angstrom"],
            model.position_matrices_angstrom,
        )
        np.testing.assert_array_equal(
            imported.auxiliary_arrays["position_operator_r_vectors"],
            model.hamiltonian.r_vectors,
        )

    def test_wannier90_tb_reconstruction_rejects_orphan_position_wsvec_arrays(self) -> None:
        imported = parse_wannier90_tb(self._tb_fixture()).to_qalc([0.0, 0.0, 0.0])
        imported.auxiliary_arrays["position_operator_wsvec_shifts"] = np.zeros(
            (1, 2, 2, 1, 3),
            dtype=np.int64,
        )
        imported.auxiliary_arrays["position_operator_wsvec_shift_counts"] = np.ones(
            (1, 2, 2),
            dtype=np.int64,
        )
        with self.assertRaisesRegex(IntegrationError, "without HR WSVEC"):
            reconstruct_wannier90_tb(imported)

    def test_wannier90_tb_position_bloch_defaults_to_hermitian_projection(self) -> None:
        parsed = parse_wannier90_tb(self._tb_fixture())
        positions = parsed.position_matrices_angstrom.copy()
        positions[0, 0, 0, 1] += 0.2j
        model = Wannier90TB(
            hamiltonian=parsed.hamiltonian,
            lattice_vectors_angstrom=parsed.lattice_vectors_angstrom,
            position_matrices_angstrom=positions,
            source_path="nonhermitian_position_fixture.tb",
        )

        raw = model.position_operator_bloch(
            [0.0, 0.0, 0.0],
            hermitian=False,
        )
        projected = model.position_operator_bloch([0.0, 0.0, 0.0])
        expected = 0.5 * (raw + raw.swapaxes(-1, -2).conj())
        np.testing.assert_allclose(projected, expected, atol=1e-14)
        np.testing.assert_allclose(
            projected,
            projected.swapaxes(-1, -2).conj(),
            atol=1e-14,
        )
        self.assertGreater(
            float(np.max(np.abs(raw - raw.swapaxes(-1, -2).conj()))),
            1.0e-3,
        )

        centers = model.wannier_centers_cart_angstrom()
        np.testing.assert_allclose(
            centers,
            np.asarray([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
            atol=1e-14,
        )
        convention_i = model.position_operator_bloch(
            [0.0, 0.0, 0.0],
            convention_ii_to_i=True,
        )
        expected_convention_i = projected.copy()
        diagonal = np.arange(2)
        for axis in range(3):
            expected_convention_i[axis, diagonal, diagonal] -= centers[:, axis]
        np.testing.assert_allclose(
            convention_i,
            expected_convention_i,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            convention_i,
            convention_i.swapaxes(-1, -2).conj(),
            atol=1e-14,
        )
        with self.assertRaisesRegex(IntegrationError, "convention_ii_to_i must be boolean"):
            model.position_operator_bloch(
                [0.0, 0.0, 0.0],
                convention_ii_to_i="yes",
            )
        with self.assertRaisesRegex(IntegrationError, "hermitian must be boolean"):
            model.position_operator_bloch(
                [0.0, 0.0, 0.0],
                hermitian="yes",
            )


    def test_wannier90_tb_wsvec_corrects_hamiltonian_and_position_interpolation(self) -> None:
        text = self._tb_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tb_path = root / "model_tb.dat"
            wsvec_path = root / "model_wsvec.dat"
            tb_path.write_text(text, encoding="utf-8")
            wsvec_path.write_text("""## written with use_ws_distance=.true.
0 0 0 1 1
1
0 0 0
0 0 0 1 2
2
0 0 0
1 0 0
0 0 0 2 1
2
0 0 0
-1 0 0
0 0 0 2 2
1
0 0 0
""", encoding="utf-8")
            model = read_wannier90_tb(tb_path, wsvec_path=wsvec_path)
        self.assertTrue(model.hamiltonian.ws_distance_enabled)
        self.assertTrue(model.hamiltonian.wsvec_supplied)
        position = model.position_operator_bloch([0.25, 0.0, 0.0])
        self.assertAlmostEqual(position[0, 0, 1].real, -0.005, places=14)
        self.assertAlmostEqual(position[0, 0, 1].imag, 0.015, places=14)
        self.assertAlmostEqual(position[0, 1, 0].real, -0.005, places=14)
        self.assertAlmostEqual(position[0, 1, 0].imag, -0.015, places=14)
        imported = model.to_qalc([0.25, 0.0, 0.0])
        self.assertTrue(imported.metadata["wsvec_file_supplied"])
        self.assertTrue(imported.metadata["wsvec_file_used"])
        self.assertIn(
            "position_operator_wsvec_shifts",
            imported.auxiliary_arrays,
        )
        self.assertIn(
            "position_operator_wsvec_shift_counts",
            imported.auxiliary_arrays,
        )
        restored = reconstruct_wannier90_tb(imported)
        for k_point in ([0.25, 0.0, 0.0], [0.37, 0.0, 0.0]):
            np.testing.assert_allclose(
                restored.hamiltonian.bloch_hamiltonian(k_point),
                model.hamiltonian.bloch_hamiltonian(k_point),
                atol=1e-13,
            )
            np.testing.assert_allclose(
                restored.position_operator_bloch(k_point),
                model.position_operator_bloch(k_point),
                atol=1e-13,
            )

    def test_wannier90_tb_parser_rejects_mismatched_position_r_order(self) -> None:
        text = self._tb_fixture().replace(
            "0 0 0\n1 1 0.1 0.0",
            "1 0 0\n1 1 0.1 0.0",
        )
        with self.assertRaisesRegex(IntegrationError, "does not match"):
            parse_wannier90_tb(text)

    def test_wannier90_tb_parser_enforces_record_and_byte_limits(self) -> None:
        text = self._tb_fixture()
        with self.assertRaisesRegex(IntegrationError, "max_records"):
            parse_wannier90_tb(text, max_records=3)
        with self.assertRaisesRegex(IntegrationError, "max_file_bytes"):
            parse_wannier90_tb(text, max_file_bytes=32)

    def test_wannier90_tb_file_reader_enforces_byte_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "large_tb.dat"
            path.write_bytes(b"x" * 100)
            with self.assertRaisesRegex(IntegrationError, "max_file_bytes"):
                read_wannier90_tb(path, max_file_bytes=16)

    def test_wsvec_averages_element_specific_shifts_and_preserves_hermiticity(self) -> None:
        hr_text = """Created for QALC WS-vector test
2
1
1
0 0 0 1 1 1.0 0.0
0 0 0 1 2 0.5 0.0
0 0 0 2 1 0.5 0.0
0 0 0 2 2 2.0 0.0
"""
        wsvec_text = """## written with use_ws_distance=.true.
0 0 0 1 1
1
0 0 0
0 0 0 1 2
2
0 0 0
1 0 0
0 0 0 2 1
2
0 0 0
-1 0 0
0 0 0 2 2
1
0 0 0
"""
        hr = parse_wannier90_hr(hr_text)
        model = parse_wannier90_wsvec(wsvec_text, hr)
        self.assertTrue(model.ws_distance_enabled)
        self.assertIsNotNone(model.wsvec_shifts)
        matrix = model.bloch_hamiltonian([0.25, 0.0, 0.0])
        expected = np.asarray(
            [
                [1.0, 0.25 + 0.25j],
                [0.25 - 0.25j, 2.0],
            ],
            dtype=np.complex128,
        )
        np.testing.assert_allclose(matrix, expected, atol=1e-14)
        imported = model.to_qalc([0.25, 0.0, 0.0])
        self.assertTrue(imported.validation.valid)
        self.assertTrue(imported.metadata["wsvec_file_used"])
        self.assertIn("number_of_WS_shifts", imported.metadata["bloch_convention"])

        restored = reconstruct_wannier90_hr(imported)
        self.assertEqual(restored.wsvec_shifts, model.wsvec_shifts)
        for k_point in ([0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.41, 0.0, 0.0]):
            np.testing.assert_allclose(
                restored.bloch_hamiltonian(k_point),
                model.bloch_hamiltonian(k_point),
                atol=1e-13,
            )

    def test_wsvec_write_ndegen_applied_is_not_applied_twice(self) -> None:
        hr_text = """Created for QALC expanded WS-vector test
1
1
1
0 0 0 1 1 2.0 0.0
"""
        hr = parse_wannier90_hr(hr_text)
        wsvec_text = """## written with use_ws_distance=.true. write_ndegen_applied=.true.
This informational WS-vector body does not match the expanded HR R list.
"""
        model = parse_wannier90_wsvec(wsvec_text, hr)
        self.assertTrue(model.wsvec_already_applied)
        self.assertIsNone(model.wsvec_shifts)
        self.assertAlmostEqual(model.bloch_hamiltonian([0.31, 0.2, 0.1])[0, 0].real, 2.0)
        restored = reconstruct_wannier90_hr(model.to_qalc([0.31, 0.2, 0.1]))
        self.assertTrue(restored.wsvec_already_applied)
        self.assertIsNone(restored.wsvec_shifts)
        np.testing.assert_allclose(
            restored.bloch_hamiltonian([0.21, 0.1, 0.0]),
            model.bloch_hamiltonian([0.21, 0.1, 0.0]),
            atol=1e-14,
        )

    def test_wannier90_snapshot_rejects_invalid_wsvec_shift_budget(self) -> None:
        hr_text = """Created for QALC snapshot WSVEC budget test
1
1
1
0 0 0 1 1 2.0 0.0
"""
        wsvec_text = """## written with use_ws_distance=.true.
0 0 0 1 1
1
0 0 0
"""
        model = parse_wannier90_wsvec(
            wsvec_text,
            parse_wannier90_hr(hr_text),
        )
        imported = model.to_qalc([0.0, 0.0, 0.0])
        imported.auxiliary_arrays["wannier90_hr_wsvec_shift_counts"] = np.asarray(
            [[[9]]],
            dtype=np.int64,
        )
        with self.assertRaisesRegex(IntegrationError, "WSVEC arrays"):
            reconstruct_wannier90_hr(imported)

    def test_wsvec_rejects_total_shift_allocation_above_limit(self) -> None:
        hr = parse_wannier90_hr("""Created for QALC WS-vector size test
1
1
1
0 0 0 1 1 2.0 0.0
""")
        wsvec = """## written with use_ws_distance=.true.
0 0 0 1 1
2
0 0 0
1 0 0
"""
        with self.assertRaisesRegex(IntegrationError, "max_total_shifts"):
            parse_wannier90_wsvec(wsvec, hr, max_total_shifts=1)

    def test_wsvec_supplied_is_distinct_from_translations_applied(self) -> None:
        hr = parse_wannier90_hr("""Created for QALC disabled WS-distance provenance test
1
1
1
0 0 0 1 1 2.0 0.0
""")
        wsvec = """## written with use_ws_distance=.false.
0 0 0 1 1
1
0 0 0
"""
        model = parse_wannier90_wsvec(wsvec, hr)
        self.assertFalse(model.ws_distance_enabled)
        self.assertFalse(model.wsvec_already_applied)
        self.assertIsNone(model.wsvec_shifts)
        imported = model.to_qalc([0.1, 0.2, 0.3])
        self.assertTrue(imported.metadata["wsvec_file_supplied"])
        self.assertFalse(imported.metadata["wsvec_file_used"])

    def test_wsvec_preapplied_weights_without_ws_distance_are_not_reapplied(self) -> None:
        hr = parse_wannier90_hr("""Created for QALC preapplied degeneracy test
1
1
1
0 0 0 1 1 2.0 0.0
""")
        wsvec = """## written with use_ws_distance=.false. write_ndegen_applied=.true.
0 0 0 1 1
1
0 0 0
"""
        model = parse_wannier90_wsvec(wsvec, hr)
        self.assertFalse(model.ws_distance_enabled)
        self.assertTrue(model.wsvec_already_applied)
        self.assertIsNone(model.wsvec_shifts)
        self.assertAlmostEqual(model.bloch_hamiltonian([0.31, 0.2, 0.1])[0, 0].real, 2.0)

    def test_wsvec_parser_rejects_text_over_byte_limit(self) -> None:
        hr = parse_wannier90_hr("""Created for QALC WS byte test
1
1
1
0 0 0 1 1 2.0 0.0
""")
        wsvec = """## written with use_ws_distance=.true.
0 0 0 1 1
1
0 0 0
"""
        with self.assertRaisesRegex(IntegrationError, "max_file_bytes"):
            parse_wannier90_wsvec(wsvec, hr, max_file_bytes=8)

    def test_wsvec_file_reader_stops_at_byte_limit(self) -> None:
        hr = parse_wannier90_hr("""Created for QALC WS byte reader test
1
1
1
0 0 0 1 1 2.0 0.0
""")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "large_wsvec.dat"
            path.write_bytes(b"x" * 100)
            with self.assertRaisesRegex(IntegrationError, "max_file_bytes"):
                read_wannier90_wsvec(path, hr, max_file_bytes=16)

    def test_wsvec_rejects_incomplete_or_mismatched_mapping(self) -> None:
        hr = parse_wannier90_hr("""Created for QALC WS-vector test
1
1
1
0 0 0 1 1 2.0 0.0
""")
        missing = """## written with use_ws_distance=.true.
"""
        with self.assertRaises(IntegrationError):
            parse_wannier90_wsvec(missing, hr)
        mismatched = """## written with use_ws_distance=.true.
1 0 0 1 1
1
0 0 0
"""
        with self.assertRaises(IntegrationError):
            parse_wannier90_wsvec(mismatched, hr)

    def test_rejects_nonhermitian_bloch_matrix_at_import(self) -> None:
        text = """Created for QALC test
1
1
1
0 0 0 1 1 1.0 0.5
"""
        model = parse_wannier90_hr(text)
        with self.assertRaises(IntegrationError):
            model.to_qalc([0, 0, 0])


class PythTBAdapterTests(unittest.TestCase):
    class FakePythTB:
        def __init__(self, matrix: np.ndarray, *, periodic: bool = True) -> None:
            self.matrix = np.asarray(matrix, dtype=np.complex128)
            self.periodic = periodic
            self.lat_vecs = np.asarray([[1.0]])
            self.orb_vecs = np.asarray([[0.0], [0.5]])
            self.periodic_dirs = [0] if periodic else []
            self.dim_r = 1
            self.dim_k = 1 if periodic else 0
            self.norb = 2
            self.spinful = False
            self.nspin = 1
            self.received_kwargs = None

        def hamiltonian(self, **kwargs):
            self.received_kwargs = kwargs
            if self.periodic:
                return self.matrix[np.newaxis, :, :]
            return self.matrix

    def test_imports_periodic_bloch_matrix_and_records_convention(self) -> None:
        matrix = np.asarray(
            [[0.2, 0.3 + 0.4j], [0.3 - 0.4j, -0.1]],
            dtype=np.complex128,
        )
        model = self.FakePythTB(matrix)
        imported = from_pythtb(
            model,
            k_point=[0.25],
            params={"mass": 0.2},
        )
        self.assertTrue(imported.validation.valid)
        self.assertEqual(imported.hamiltonian.dimension, 2)
        self.assertEqual(imported.metadata["provider"], "PythTB")
        self.assertEqual(imported.metadata["k_point_reduced"], [0.25])
        self.assertIn("convention I", imported.metadata["bloch_convention"])
        self.assertEqual(
            imported.metadata["source_geometry"]["lattice_vectors_cartesian"],
            [[1.0]],
        )
        self.assertEqual(
            imported.metadata["source_geometry"]["orbital_positions_reduced"],
            [[0.0], [0.5]],
        )
        self.assertEqual(imported.metadata["source_geometry"]["periodic_directions"], [0])
        self.assertFalse(imported.metadata["source_geometry"]["spinful"])
        self.assertEqual(model.received_kwargs["flatten_spin_axis"], True)
        self.assertEqual(imported.metadata["source_model_snapshot"]["status"], "matrix_only")
        self.assertEqual(imported.auxiliary_arrays, {})
        np.testing.assert_allclose(
            imported.hamiltonian.assemble(format="dense"),
            matrix,
            atol=1e-14,
        )

    def test_imports_finite_zero_dimensional_model_without_k_point(self) -> None:
        matrix = np.asarray([[1.0, -0.5], [-0.5, 2.0]], dtype=np.complex128)
        model = self.FakePythTB(matrix, periodic=False)
        imported = from_pythtb(model)
        self.assertTrue(imported.validation.valid)
        self.assertIsNone(imported.metadata["k_point_reduced"])
        self.assertEqual(imported.metadata["source_geometry"]["periodic_directions"], [])
        self.assertEqual(imported.metadata["source_geometry"]["reciprocal_space_dimension"], 0)
        self.assertNotIn("k_pts", model.received_kwargs)
        np.testing.assert_allclose(
            imported.hamiltonian.assemble(format="dense"),
            matrix,
            atol=1e-14,
        )

    def test_reconstruction_rejects_matrix_only_fake_provider(self) -> None:
        model = self.FakePythTB(np.eye(2))
        imported = from_pythtb(model, k_point=[0.1])
        with self.assertRaisesRegex(IntegrationError, "does not contain"):
            reconstruct_pythtb_model(imported)

    def test_rejects_parameter_sweeps_for_single_matrix_import(self) -> None:
        model = self.FakePythTB(np.eye(2))
        with self.assertRaises(IntegrationError):
            from_pythtb(model, k_point=[0.1], params={"mass": [0.0, 1.0]})
        self.assertIsNone(model.received_kwargs)

    def test_rejects_inconsistent_source_geometry_metadata(self) -> None:
        model = self.FakePythTB(np.eye(2))
        model.orb_vecs = np.asarray([[0.0], [0.5], [0.75]])
        with self.assertRaises(IntegrationError):
            from_pythtb(model, k_point=[0.1])

    def test_rejects_unflattened_multi_k_or_non_square_output(self) -> None:
        class BadShape:
            def hamiltonian(self, **kwargs):
                return np.zeros((2, 2, 2), dtype=np.complex128)

        with self.assertRaises(IntegrationError):
            from_pythtb(BadShape(), k_point=[0.1])

    def test_rejects_nonhermitian_pythtb_result(self) -> None:
        model = self.FakePythTB(np.asarray([[0.0, 1.0], [0.0, 0.0]]))
        with self.assertRaises(IntegrationError):
            from_pythtb(model, k_point=[0.2])

    def test_rejects_object_without_pythtb_hamiltonian_method(self) -> None:
        with self.assertRaises(IntegrationError):
            from_pythtb(object())


class KwantAdapterTests(unittest.TestCase):
    class FakeKwantSystem:
        def __init__(self, matrix: np.ndarray, orbitals=(1, 2)) -> None:
            self.matrix = sparse.csr_matrix(matrix)
            self.orbitals = np.asarray(orbitals, dtype=np.int64)
            self.received_kwargs = None

        def hamiltonian_submatrix(self, **kwargs):
            self.received_kwargs = kwargs
            return self.matrix, self.orbitals, self.orbitals.copy()

    def test_imports_sparse_matrix_and_retains_orbital_layout(self) -> None:
        system = self.FakeKwantSystem(
            np.asarray([[1.0, 0.2j, 0.0], [-0.2j, 2.0, 0.1], [0.0, 0.1, 3.0]])
        )
        imported = from_kwant(system, params={"gate": 0.25})
        self.assertTrue(imported.validation.valid)
        self.assertEqual(imported.hamiltonian.dimension, 3)
        self.assertEqual(imported.metadata["provider"], "Kwant")
        self.assertEqual(imported.metadata["orbitals_per_site"], [1, 2])
        self.assertIn("not inferred", imported.metadata["energy_unit"])
        self.assertEqual(system.received_kwargs["sparse"], True)
        self.assertEqual(system.received_kwargs["params"], {"gate": 0.25})
        self.assertEqual(imported.metadata["source_model_snapshot"]["status"], "matrix_only")
        self.assertEqual(imported.auxiliary_arrays, {})

    def test_kwant_snapshot_captures_public_site_positions_and_labels(self) -> None:
        from types import SimpleNamespace

        system = self.FakeKwantSystem(
            np.asarray([[1.0, -0.4], [-0.4, 2.0]]),
            orbitals=(1, 1),
        )
        system.sites = [
            SimpleNamespace(
                pos=(0.0, 0.0),
                family=SimpleNamespace(name="left"),
                tag=(0, 0),
            ),
            SimpleNamespace(
                pos=(1.0, 0.5),
                family=SimpleNamespace(name="right"),
                tag=(1, 0),
            ),
        ]
        system.leads = []

        imported = from_kwant(system)
        snapshot = imported.metadata["source_model_snapshot"]

        self.assertEqual(snapshot["status"], "serialized")
        self.assertEqual(snapshot["site_count"], 2)
        self.assertEqual(snapshot["real_space_dimension"], 2)
        self.assertEqual(snapshot["lead_count"], 0)
        self.assertEqual(snapshot["source_site_family_names"], ["left", "right"])
        np.testing.assert_allclose(
            imported.auxiliary_arrays["kwant_site_positions"],
            np.asarray([[0.0, 0.0], [1.0, 0.5]]),
        )

    def test_rejects_non_hermitian_external_matrix(self) -> None:
        system = self.FakeKwantSystem(np.asarray([[0.0, 1.0], [0.0, 0.0]]), orbitals=(1, 1))
        with self.assertRaises(IntegrationError):
            from_kwant(system)

    def test_rejects_inconsistent_orbital_layout(self) -> None:
        class BadLayout:
            def hamiltonian_submatrix(self, **kwargs):
                return sparse.eye(2), np.asarray([1, 1]), np.asarray([2])

        with self.assertRaises(IntegrationError):
            from_kwant(BadLayout())

    def test_rejects_matrix_shape_that_disagrees_with_orbital_counts(self) -> None:
        class BadShape:
            def hamiltonian_submatrix(self, **kwargs):
                return sparse.eye(3), np.asarray([1, 1]), np.asarray([1, 1])

        with self.assertRaises(IntegrationError):
            from_kwant(BadShape())

    def test_rejects_objects_without_kwant_matrix_method(self) -> None:
        with self.assertRaises(IntegrationError):
            from_kwant(object())


if __name__ == "__main__":
    unittest.main(verbosity=2)
