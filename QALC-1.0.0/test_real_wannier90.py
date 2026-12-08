"""Reference integration against the official Wannier90 silicon tutorial output.

The real data files are downloaded by the dedicated CI job from a pinned
upstream tutorial revision. They are not redistributed in the QALC repository.
"""

from __future__ import annotations

import os
from pathlib import Path
import unittest

import numpy as np

from qalc_integrations import read_wannier90_hr, read_wannier90_tb


def _read_kpoints(path: Path) -> np.ndarray:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise AssertionError("Wannier90 k-point file is empty")
    count_tokens = lines[0].split()
    if len(count_tokens) != 1:
        raise AssertionError("Wannier90 k-point header must contain one count")
    count = int(count_tokens[0])
    rows = [[float(value) for value in line.split()] for line in lines[1:]]
    if len(rows) != count or any(len(row) < 3 for row in rows):
        raise AssertionError("Wannier90 k-point count or record width is invalid")
    points = np.asarray([row[:3] for row in rows], dtype=np.float64)
    if not np.all(np.isfinite(points)):
        raise AssertionError("Wannier90 k-point file contains non-finite values")
    return points


def _read_band_blocks(path: Path, expected_points: int) -> np.ndarray:
    blocks: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            if current:
                blocks.append(current)
                current = []
            continue
        columns = line.split()
        if len(columns) != 2:
            raise AssertionError(
                f"band reference line {line_number} must contain distance and energy"
            )
        try:
            distance, energy = (float(value) for value in columns)
        except ValueError as exc:
            raise AssertionError(
                f"band reference line {line_number} contains invalid numeric data"
            ) from exc
        if not np.isfinite(distance) or not np.isfinite(energy):
            raise AssertionError(
                f"band reference line {line_number} contains non-finite data"
            )
        current.append((distance, energy))
    if current:
        blocks.append(current)

    if not blocks or any(len(block) != expected_points for block in blocks):
        raise AssertionError(
            "reference band blocks do not match the k-point path length"
        )
    distances = np.asarray([row[0] for row in blocks[0]], dtype=np.float64)
    for block in blocks[1:]:
        block_distances = np.asarray([row[0] for row in block], dtype=np.float64)
        np.testing.assert_allclose(block_distances, distances, atol=1e-7, rtol=1e-7)
    energies = np.asarray(
        [[row[1] for row in block] for block in blocks],
        dtype=np.float64,
    )
    return energies


class OfficialWannier90ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        environment_names = (
            "QALC_WANNIER90_HR_FILE",
            "QALC_WANNIER90_KPT_FILE",
            "QALC_WANNIER90_BAND_FILE",
        )
        values = [os.environ.get(name) for name in environment_names]
        if any(not value for value in values):
            raise unittest.SkipTest(
                "official Wannier90 reference files are supplied only in the dedicated CI job"
            )
        cls.hr_path, cls.kpt_path, cls.band_path = (
            Path(value) for value in values if value is not None
        )
        for path in (cls.hr_path, cls.kpt_path, cls.band_path):
            if not path.is_file():
                raise AssertionError(f"reference file does not exist: {path}")

    def test_official_silicon_hr_reproduces_all_eight_reference_bands(self) -> None:
        hr = read_wannier90_hr(self.hr_path)
        self.assertEqual(hr.num_wann, 8)
        self.assertEqual(hr.nrpts, 93)
        self.assertTrue(np.all(hr.degeneracies > 0))

        kpoints = _read_kpoints(self.kpt_path)
        reference_bands = _read_band_blocks(
            self.band_path,
            expected_points=int(kpoints.shape[0]),
        )
        self.assertEqual(kpoints.shape, (190, 3))
        self.assertEqual(reference_bands.shape, (8, 190))

        maximum_error = 0.0
        maximum_hermiticity_residual = 0.0
        maximum_eigenpair_residual = 0.0
        for point_index, k_point in enumerate(kpoints):
            imported = hr.to_qalc(k_point)
            self.assertFalse(imported.hamiltonian.generalized)
            self.assertIsNone(imported.hamiltonian.overlap)
            matrix = imported.hamiltonian.assemble(format="dense")
            scale = max(1.0, float(np.linalg.norm(matrix, ord="fro")))
            hermiticity_residual = float(
                np.linalg.norm(matrix - matrix.conj().T, ord="fro") / scale
            )
            maximum_hermiticity_residual = max(
                maximum_hermiticity_residual,
                hermiticity_residual,
            )
            eigenpairs = imported.hamiltonian.eigenpairs(k=hr.num_wann)
            maximum_eigenpair_residual = max(
                maximum_eigenpair_residual,
                float(eigenpairs.residuals.max(initial=0.0)),
            )
            point_error = float(
                np.max(np.abs(eigenpairs.eigenvalues - reference_bands[:, point_index]))
            )
            maximum_error = max(maximum_error, point_error)

        print(
            "Official Wannier90 silicon reference: "
            f"max_band_error_eV={maximum_error:.12g}, "
            f"max_hermiticity_residual={maximum_hermiticity_residual:.3g}, "
            f"max_eigenpair_residual={maximum_eigenpair_residual:.3g}, "
            f"bands={hr.num_wann}, k_points={kpoints.shape[0]}"
        )
        self.assertLess(maximum_hermiticity_residual, 1.0e-10)
        self.assertLess(maximum_eigenpair_residual, 1.0e-10)
        self.assertLess(
            maximum_error,
            1.0e-4,
            msg=(
                "QALC interpolation differs from the pinned Wannier90 band reference; "
                f"maximum absolute error was {maximum_error:.6g} eV"
            ),
        )



class OfficialWannier90LaCoO3ReferenceTests(unittest.TestCase):
    """Pinned real-material reference for Wannier90 WS-distance interpolation."""

    @classmethod
    def setUpClass(cls) -> None:
        environment_names = (
            "QALC_WANNIER90_LCO_HR_FILE",
            "QALC_WANNIER90_LCO_WSVEC_FILE",
            "QALC_WANNIER90_LCO_KPT_FILE",
            "QALC_WANNIER90_LCO_BAND_FILE",
        )
        values = [os.environ.get(name) for name in environment_names]
        if any(not value for value in values):
            raise unittest.SkipTest(
                "official LaCoO3 reference files are supplied only in the dedicated CI job"
            )
        (
            cls.hr_path,
            cls.wsvec_path,
            cls.kpt_path,
            cls.band_path,
        ) = (Path(value) for value in values if value is not None)
        for path in (cls.hr_path, cls.wsvec_path, cls.kpt_path, cls.band_path):
            if not path.is_file():
                raise AssertionError(f"reference file does not exist: {path}")

    def test_official_lacoo_hr_wsvec_reproduces_reference_band(self) -> None:
        hr = read_wannier90_hr(
            self.hr_path,
            wsvec_path=self.wsvec_path,
        )
        self.assertEqual(hr.num_wann, 1)
        self.assertEqual(hr.nrpts, 397)
        self.assertTrue(hr.ws_distance_enabled)
        self.assertFalse(hr.wsvec_already_applied)
        self.assertIsNotNone(hr.wsvec_shifts)
        kpoints = _read_kpoints(self.kpt_path)
        reference = np.loadtxt(self.band_path, dtype=np.float64)
        self.assertEqual(kpoints.shape, (371, 3))
        self.assertEqual(reference.shape, (371, 2))

        maximum_error = 0.0
        maximum_imaginary_part = 0.0
        maximum_hermiticity_residual = 0.0
        maximum_eigenpair_residual = 0.0
        for index, k_point in enumerate(kpoints):
            imported = hr.to_qalc(k_point)
            matrix = imported.hamiltonian.assemble(format="dense")
            maximum_imaginary_part = max(
                maximum_imaginary_part,
                float(np.max(np.abs(matrix.imag))),
            )
            scale = max(1.0, float(np.linalg.norm(matrix, ord="fro")))
            maximum_hermiticity_residual = max(
                maximum_hermiticity_residual,
                float(
                    np.linalg.norm(matrix - matrix.conj().T, ord="fro") / scale
                ),
            )
            eigenpairs = imported.hamiltonian.eigenpairs(k=1)
            maximum_eigenpair_residual = max(
                maximum_eigenpair_residual,
                float(eigenpairs.residuals.max(initial=0.0)),
            )
            maximum_error = max(
                maximum_error,
                abs(float(eigenpairs.eigenvalues[0]) - float(reference[index, 1])),
            )
        print(
            "Official Wannier90 LaCoO3 reference: "
            f"max_band_error_eV={maximum_error:.12g}, "
            f"max_hermiticity_residual={maximum_hermiticity_residual:.3g}, "
            f"max_eigenpair_residual={maximum_eigenpair_residual:.3g}, "
            f"max_imaginary_part={maximum_imaginary_part:.3g}, "
            f"bands=1, k_points={kpoints.shape[0]}"
        )
        self.assertLess(maximum_hermiticity_residual, 1.0e-10)
        self.assertLess(maximum_eigenpair_residual, 1.0e-10)
        self.assertLess(maximum_imaginary_part, 1.0e-10)
        self.assertLess(
            maximum_error,
            5.0e-5,
            msg=(
                "QALC WS-distance interpolation differs from the pinned LaCoO3 "
                f"reference; maximum absolute error was {maximum_error:.6g} eV"
            ),
        )




class OfficialWannier90CrI3WSVecReferenceTests(unittest.TestCase):
    """Large, material-identified Wannier90 HR+WSVEC band-path regression.

    The pinned source describes these data as spin-orbit-coupled Wannier data
    for a monolayer of CrI3. It provides hr.dat and wsvec.dat, but no combined
    tb.dat; this test therefore validates Hamiltonian interpolation only.
    """

    @classmethod
    def setUpClass(cls) -> None:
        environment_names = (
            "QALC_WANNIER90_CRI3_HR_FILE",
            "QALC_WANNIER90_CRI3_WSVEC_FILE",
            "QALC_WANNIER90_CRI3_KPT_FILE",
            "QALC_WANNIER90_CRI3_BAND_FILE",
        )
        values = [os.environ.get(name) for name in environment_names]
        if any(not value for value in values):
            raise unittest.SkipTest(
                "pinned CrI3 HR/WSVEC and band references are supplied only in the dedicated CI job"
            )
        (
            cls.hr_path,
            cls.wsvec_path,
            cls.kpt_path,
            cls.band_path,
        ) = (Path(value) for value in values if value is not None)
        for path in (cls.hr_path, cls.wsvec_path, cls.kpt_path, cls.band_path):
            if not path.is_file():
                raise AssertionError(f"CrI3 reference file does not exist: {path}")

    def test_cri3_spinor_hr_wsvec_reproduces_all_reference_bands(self) -> None:
        hr = read_wannier90_hr(
            self.hr_path,
            wsvec_path=self.wsvec_path,
        )
        self.assertEqual(hr.num_wann, 56)
        self.assertEqual(hr.nrpts, 83)
        self.assertTrue(hr.ws_distance_enabled)
        self.assertFalse(hr.wsvec_already_applied)
        self.assertTrue(hr.wsvec_supplied)
        self.assertIsNotNone(hr.wsvec_shifts)
        self.assertEqual(len(hr.wsvec_shifts), 83 * 56 * 56)

        group_sizes = [len(group) for group in hr.wsvec_shifts]
        self.assertEqual(min(group_sizes), 1)
        self.assertEqual(max(group_sizes), 3)
        self.assertEqual(sum(group_sizes), 262616)
        nonzero_translation_records = sum(
            1
            for group in hr.wsvec_shifts
            for translation in group
            if any(int(component) != 0 for component in translation)
        )
        self.assertEqual(nonzero_translation_records, 23444)

        kpoints = _read_kpoints(self.kpt_path)
        reference_bands = _read_band_blocks(
            self.band_path,
            expected_points=int(kpoints.shape[0]),
        )
        self.assertEqual(kpoints.shape, (2395, 3))
        self.assertEqual(reference_bands.shape, (56, 2395))

        maximum_band_error = 0.0
        maximum_hermiticity_residual = 0.0
        maximum_eigenpair_residual = 0.0
        maximum_imaginary_part = 0.0
        for point_index, k_point in enumerate(kpoints):
            imported = hr.to_qalc(k_point)
            self.assertFalse(imported.hamiltonian.generalized)
            self.assertIsNone(imported.hamiltonian.overlap)
            matrix = imported.hamiltonian.assemble(format="dense")
            matrix_scale = max(1.0, float(np.linalg.norm(matrix, ord="fro")))
            maximum_hermiticity_residual = max(
                maximum_hermiticity_residual,
                float(
                    np.linalg.norm(matrix - matrix.conj().T, ord="fro")
                    / matrix_scale
                ),
            )
            maximum_imaginary_part = max(
                maximum_imaginary_part,
                float(np.max(np.abs(matrix.imag))),
            )
            eigenpairs = imported.hamiltonian.eigenpairs(k=hr.num_wann)
            maximum_eigenpair_residual = max(
                maximum_eigenpair_residual,
                float(eigenpairs.residuals.max(initial=0.0)),
            )
            point_error = float(
                np.max(
                    np.abs(
                        eigenpairs.eigenvalues - reference_bands[:, point_index]
                    )
                )
            )
            maximum_band_error = max(maximum_band_error, point_error)

        print(
            "Pinned CrI3 monolayer SOC Wannier90 HR+WSVEC reference: "
            f"wannier_functions={hr.num_wann}, R_vectors={hr.nrpts}, "
            f"wsvec_groups={len(group_sizes)}, "
            f"wsvec_translation_records={sum(group_sizes)}, "
            f"nonzero_translation_records={nonzero_translation_records}, "
            f"k_points={kpoints.shape[0]}, "
            f"max_band_error_eV={maximum_band_error:.12g}, "
            f"max_hermiticity_residual={maximum_hermiticity_residual:.3g}, "
            f"max_eigenpair_residual={maximum_eigenpair_residual:.3g}, "
            f"max_imaginary_part={maximum_imaginary_part:.3g}"
        )
        self.assertLess(maximum_hermiticity_residual, 1.0e-10)
        self.assertLess(maximum_eigenpair_residual, 1.0e-9)
        self.assertLess(maximum_imaginary_part, 1.0e-10)
        self.assertLess(
            maximum_band_error,
            1.0e-4,
            msg=(
                "QALC CrI3 HR+WSVEC interpolation differs from the pinned "
                "Wannier90 band-path reference; maximum absolute error was "
                f"{maximum_band_error:.6g} eV"
            ),
        )


class OfficialWannier90CombinedTBReferenceTests(unittest.TestCase):
    """Parser regression against the real Fe combined-TB file in the pinned upstream tutorial."""

    @classmethod
    def setUpClass(cls) -> None:
        value = os.environ.get("QALC_WANNIER90_FE_TB_FILE")
        if not value:
            raise unittest.SkipTest(
                "official Fe combined-TB reference is supplied only in the dedicated CI job"
            )
        cls.tb_path = Path(value)
        if not cls.tb_path.is_file():
            raise AssertionError(f"reference file does not exist: {cls.tb_path}")

    def test_official_fe_combined_tb_preserves_real_material_data(self) -> None:
        tb = read_wannier90_tb(self.tb_path)
        self.assertEqual(tb.hamiltonian.num_wann, 18)
        self.assertEqual(tb.hamiltonian.nrpts, 27)
        np.testing.assert_array_equal(
            tb.hamiltonian.degeneracies,
            np.ones(27, dtype=np.int64),
        )
        np.testing.assert_allclose(
            tb.lattice_vectors_angstrom,
            np.asarray([
                [1.43499629539393, 1.43499629539393, 1.43499629539393],
                [-1.43499629539393, 1.43499629539393, 1.43499629539393],
                [-1.43499629539393, -1.43499629539393, 1.43499629539393],
            ]),
            atol=1.0e-12,
            rtol=0.0,
        )
        self.assertEqual(
            tb.position_matrices_angstrom.shape,
            (27, 3, 18, 18),
        )

        # Independent fixed anchors obtained by summing the pinned source file's
        # real-space blocks at Gamma (all 27 degeneracy weights are one).
        gamma_h = tb.hamiltonian.bloch_hamiltonian([0.0, 0.0, 0.0])
        self.assertAlmostEqual(float(gamma_h[0, 0].real), 34.3117707596, places=8)
        self.assertAlmostEqual(float(gamma_h[17, 17].real), 15.3450365640, places=8)
        self.assertLess(float(np.max(np.abs(gamma_h - gamma_h.conj().T))), 1.0e-9)

        gamma_position = tb.position_operator_bloch([0.0, 0.0, 0.0])
        self.assertEqual(gamma_position.shape, (3, 18, 18))
        self.assertTrue(np.all(np.isfinite(gamma_position.real)))
        self.assertTrue(np.all(np.isfinite(gamma_position.imag)))
        self.assertAlmostEqual(
            float(gamma_position[0, 0, 0].real),
            -0.58700089436,
            places=8,
        )

        imported = tb.to_qalc([0.0, 0.0, 0.0])
        self.assertTrue(imported.validation.valid)
        self.assertEqual(imported.metadata["source_format"], "seedname_tb.dat")
        self.assertEqual(
            imported.metadata["position_operator"]["array_shape"],
            [27, 3, 18, 18],
        )
        self.assertIn(
            "position_operator_real_space_angstrom",
            imported.auxiliary_arrays,
        )
        self.assertIn("position_operator_r_vectors", imported.auxiliary_arrays)
        print(
            "Official Wannier90 Fe combined-TB reference: "
            "Wannier functions=18, R vectors=27, "
            f"Gamma_H11={gamma_h[0, 0].real:.12g} eV, "
            f"Gamma_H18,18={gamma_h[17, 17].real:.12g} eV, "
            f"Gamma_r_x,1,1={gamma_position[0, 0, 0].real:.12g} Angstrom"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
