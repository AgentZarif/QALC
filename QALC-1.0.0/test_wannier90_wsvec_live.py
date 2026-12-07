"""Live real-file check of Wannier90 TB + pair-specific WSVEC interpolation.

The pinned input pair comes from the test data of mathunje/sbewh.  Its
independent C++ reader expands each (R,m,n) element over R+T for both the
Hamiltonian and all three position components.  This test constructs that
expanded real-space representation separately and compares its direct
Fourier sum with QALC's folded-grid phase-average implementation.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qalc_bundle import load_model_bundle, save_model_bundle
from qalc_integrations import read_wannier90_tb


def _expanded_real_space_reference(model):
    """Expand each (R,m,n) over R+T, like an independent real-space reader."""
    ham = model.hamiltonian
    n = ham.num_wann
    h_blocks: dict[tuple[int, int, int], np.ndarray] = {}
    position_blocks: dict[tuple[int, int, int], np.ndarray] = {}

    for ir, r_vector in enumerate(ham.r_vectors):
        degeneracy = float(ham.degeneracies[ir])
        for row in range(n):
            for column in range(n):
                shift_index = ir * n * n + row * n + column
                shifts = ham.wsvec_shifts[shift_index]
                weight = 1.0 / (degeneracy * len(shifts))
                for shift in shifts:
                    expanded_r = tuple(
                        int(r_vector[axis]) + int(shift[axis])
                        for axis in range(3)
                    )
                    h_block = h_blocks.setdefault(
                        expanded_r,
                        np.zeros((n, n), dtype=np.complex128),
                    )
                    p_block = position_blocks.setdefault(
                        expanded_r,
                        np.zeros((3, n, n), dtype=np.complex128),
                    )
                    h_block[row, column] += (
                        ham.hopping_matrices[ir, row, column] * weight
                    )
                    p_block[:, row, column] += (
                        model.position_matrices_angstrom[ir, :, row, column]
                        * weight
                    )

    return h_blocks, position_blocks


def _fourier_sum(blocks, k_point, *, position: bool):
    """Fourier-sum an already expanded R -> operator dictionary."""
    vectors = list(blocks)
    phases = np.exp(
        2.0j * np.pi
        * (np.asarray(vectors, dtype=np.float64) @ np.asarray(k_point, dtype=np.float64))
    )
    arrays = np.asarray([blocks[vector] for vector in vectors], dtype=np.complex128)
    if position:
        return np.einsum("r,raij->aij", phases, arrays, optimize=True)
    return np.einsum("r,rij->ij", phases, arrays, optimize=True)


def _serialize_expanded_tb_dat(model, h_blocks, position_blocks) -> str:
    """Write an expanded-R TB file with all degeneracy weights already applied."""
    n = model.hamiltonian.num_wann
    vectors = sorted(h_blocks)
    lines = ["Expanded from the pinned TB+WSVEC reference"]
    lines.extend(
        " ".join(f"{float(value):.16g}" for value in row)
        for row in model.lattice_vectors_angstrom
    )
    lines.extend([str(n), str(len(vectors))])
    lines.append(" ".join("1" for _ in vectors))

    for vector in vectors:
        lines.append(" ".join(str(value) for value in vector))
        for row in range(n):
            for column in range(n):
                value = h_blocks[vector][row, column]
                lines.append(
                    f"{row + 1} {column + 1} "
                    f"{value.real:.17g} {value.imag:.17g}"
                )

    for vector in vectors:
        lines.append(" ".join(str(value) for value in vector))
        for row in range(n):
            for column in range(n):
                values = position_blocks[vector][:, row, column]
                components = []
                for value in values:
                    components.extend((f"{value.real:.17g}", f"{value.imag:.17g}"))
                lines.append(
                    f"{row + 1} {column + 1} " + " ".join(components)
                )
    return "\\n".join(lines) + "\\n"


@unittest.skipUnless(
    os.environ.get("QALC_WANNIER90_TB_WSVEC_FILE")
    and os.environ.get("QALC_WANNIER90_TB_WSVEC_MAP_FILE"),
    "pinned combined-TB/WSVEC pair is supplied only in the dedicated live CI step",
)
class LiveWannier90TBWSVecReferenceTests(unittest.TestCase):
    """Compare QALC's real-file WSVEC interpolation with expanded-R sums."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tb_path = Path(os.environ["QALC_WANNIER90_TB_WSVEC_FILE"])
        cls.wsvec_path = Path(os.environ["QALC_WANNIER90_TB_WSVEC_MAP_FILE"])
        for path in (cls.tb_path, cls.wsvec_path):
            if not path.is_file():
                raise AssertionError(f"pinned WSVEC reference file is missing: {path}")
        cls.model = read_wannier90_tb(
            cls.tb_path,
            wsvec_path=cls.wsvec_path,
        )

    def test_real_tb_wsvec_matches_independent_expanded_r_interpolation(self) -> None:
        model = self.model
        self.assertEqual(model.hamiltonian.num_wann, 2)
        self.assertEqual(model.hamiltonian.nrpts, 21)
        self.assertTrue(model.hamiltonian.ws_distance_enabled)
        self.assertTrue(model.hamiltonian.wsvec_supplied)
        self.assertFalse(model.hamiltonian.wsvec_already_applied)
        self.assertIsNotNone(model.hamiltonian.wsvec_shifts)
        self.assertEqual(len(model.hamiltonian.wsvec_shifts), 21 * 2 * 2)

        shift_counts = np.asarray(
            [len(group) for group in model.hamiltonian.wsvec_shifts],
            dtype=np.int64,
        )
        self.assertEqual(int(np.min(shift_counts)), 1)
        self.assertEqual(int(np.max(shift_counts)), 4)

        # These two source values are also checked by the pinned fixture
        # repository's independent C++ Wannier90 reader test.
        zero_indices = np.flatnonzero(
            np.all(model.hamiltonian.r_vectors == 0, axis=1)
        )
        self.assertEqual(zero_indices.size, 1)
        ir0 = int(zero_indices[0])
        self.assertAlmostEqual(
            float(model.hamiltonian.hopping_matrices[ir0, 0, 1].real),
            0.14439922,
            delta=2.0e-8,
        )
        self.assertAlmostEqual(
            float(model.position_matrices_angstrom[ir0, 1, 1, 0].real),
            -0.087281205,
            delta=2.0e-8,
        )

        h_expanded, position_expanded = _expanded_real_space_reference(model)
        # For this fixture R+T maps back onto the same 21 unique lattice
        # vectors, but different orbital pairs use different translations.
        self.assertEqual(len(h_expanded), model.hamiltonian.nrpts)
        self.assertEqual(set(h_expanded), set(position_expanded))
        self.assertTrue(
            any(
                tuple(int(x) for x in shift) != (0, 0, 0)
                for group in model.hamiltonian.wsvec_shifts
                for shift in group
            )
        )

        k_points = np.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.123, -0.217, 0.071],
                [0.25, 0.5, 0.0],
                [1.0 / 3.0, -0.2, 0.11],
                [-0.37, 0.19, -0.27],
                [0.41, 0.07, 0.33],
                [-0.11, -0.29, 0.17],
            ],
            dtype=np.float64,
        )
        maximum_hamiltonian_error = 0.0
        maximum_raw_position_error = 0.0
        maximum_projected_position_error = 0.0
        maximum_raw_position_residual = 0.0

        for k_point in k_points:
            h_reference = _fourier_sum(
                h_expanded,
                k_point,
                position=False,
            )
            p_reference_raw = _fourier_sum(
                position_expanded,
                k_point,
                position=True,
            )
            p_reference_projected = 0.5 * (
                p_reference_raw + p_reference_raw.swapaxes(-1, -2).conj()
            )

            h_qalc = model.hamiltonian.bloch_hamiltonian(k_point)
            p_qalc_raw = model.position_operator_bloch(
                k_point,
                hermitian=False,
            )
            p_qalc_projected = model.position_operator_bloch(k_point)

            maximum_hamiltonian_error = max(
                maximum_hamiltonian_error,
                float(np.max(np.abs(h_qalc - h_reference))),
            )
            maximum_raw_position_error = max(
                maximum_raw_position_error,
                float(np.max(np.abs(p_qalc_raw - p_reference_raw))),
            )
            maximum_projected_position_error = max(
                maximum_projected_position_error,
                float(np.max(np.abs(p_qalc_projected - p_reference_projected))),
            )
            maximum_raw_position_residual = max(
                maximum_raw_position_residual,
                float(
                    np.max(
                        np.abs(
                            p_qalc_raw - p_qalc_raw.swapaxes(-1, -2).conj()
                        )
                    )
                ),
            )

        print(
            "Pinned real Wannier90 TB+WSVEC reference: "
            f"wannier_functions=2, R_vectors=21, "
            f"expanded_R_vectors={len(h_expanded)}, k_points={len(k_points)}, "
            f"max_hamiltonian_error_eV={maximum_hamiltonian_error:.12g}, "
            f"max_raw_position_error_A={maximum_raw_position_error:.12g}, "
            f"max_projected_position_error_A={maximum_projected_position_error:.12g}, "
            f"max_raw_position_hermiticity_residual_A={maximum_raw_position_residual:.12g}"
        )
        self.assertLess(maximum_hamiltonian_error, 1.0e-10)
        self.assertLess(maximum_raw_position_error, 1.0e-10)
        self.assertLess(maximum_projected_position_error, 1.0e-10)

    def test_write_ndegen_applied_tb_does_not_apply_informational_wsvec_twice(self) -> None:
        model = self.model
        h_expanded, position_expanded = _expanded_real_space_reference(model)
        original_wsvec = self.wsvec_path.read_text(encoding="utf-8")
        header, separator, body = original_wsvec.partition("\\n")
        self.assertTrue(separator)
        expanded_header = header + " write_ndegen_applied=.true."

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expanded_tb_path = root / "expanded_tb.dat"
            informational_wsvec_path = root / "expanded_wsvec.dat"
            expanded_tb_path.write_text(
                _serialize_expanded_tb_dat(model, h_expanded, position_expanded),
                encoding="utf-8",
            )
            informational_wsvec_path.write_text(
                expanded_header + "\\n" + body,
                encoding="utf-8",
            )
            expanded_model = read_wannier90_tb(
                expanded_tb_path,
                wsvec_path=informational_wsvec_path,
            )

        self.assertEqual(expanded_model.hamiltonian.nrpts, len(h_expanded))
        np.testing.assert_array_equal(
            expanded_model.hamiltonian.degeneracies,
            np.ones(len(h_expanded), dtype=np.int64),
        )
        self.assertTrue(expanded_model.hamiltonian.wsvec_supplied)
        self.assertTrue(expanded_model.hamiltonian.wsvec_already_applied)
        self.assertIsNone(expanded_model.hamiltonian.wsvec_shifts)

        k_points = np.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.123, -0.217, 0.071],
                [0.25, 0.5, 0.0],
                [-0.37, 0.19, -0.27],
            ],
            dtype=np.float64,
        )
        maximum_hamiltonian_error = 0.0
        maximum_raw_position_error = 0.0
        for k_point in k_points:
            h_reference = _fourier_sum(h_expanded, k_point, position=False)
            p_reference = _fourier_sum(
                position_expanded,
                k_point,
                position=True,
            )
            maximum_hamiltonian_error = max(
                maximum_hamiltonian_error,
                float(
                    np.max(
                        np.abs(
                            expanded_model.hamiltonian.bloch_hamiltonian(k_point)
                            - h_reference
                        )
                    )
                ),
            )
            maximum_raw_position_error = max(
                maximum_raw_position_error,
                float(
                    np.max(
                        np.abs(
                            expanded_model.position_operator_bloch(
                                k_point,
                                hermitian=False,
                            )
                            - p_reference
                        )
                    )
                ),
            )

        print(
            "Wannier90 write_ndegen_applied=true regression: "
            f"expanded_R_vectors={expanded_model.hamiltonian.nrpts}, "
            f"k_points={len(k_points)}, "
            f"max_hamiltonian_error_eV={maximum_hamiltonian_error:.12g}, "
            f"max_raw_position_error_A={maximum_raw_position_error:.12g}, "
            "informational_wsvec_not_reapplied=True"
        )
        self.assertLess(maximum_hamiltonian_error, 1.0e-10)
        self.assertLess(maximum_raw_position_error, 1.0e-10)

    def test_real_tb_wsvec_bundle_roundtrip_preserves_translation_mapping(self) -> None:
        model = self.model
        imported = model.to_qalc([0.17, -0.13, 0.09])
        self.assertTrue(imported.metadata["wsvec_file_supplied"])
        self.assertTrue(imported.metadata["wsvec_file_used"])
        self.assertIn("position_operator_wsvec_shifts", imported.auxiliary_arrays)
        self.assertIn("position_operator_wsvec_shift_counts", imported.auxiliary_arrays)

        with tempfile.TemporaryDirectory() as temporary:
            bundle_path = Path(temporary) / "wannier90-wsvec-position.qalc"
            save_model_bundle(imported, bundle_path)
            loaded = load_model_bundle(bundle_path)
            np.testing.assert_array_equal(
                loaded.auxiliary_arrays["position_operator_wsvec_shifts"],
                imported.auxiliary_arrays["position_operator_wsvec_shifts"],
            )
            np.testing.assert_array_equal(
                loaded.auxiliary_arrays["position_operator_wsvec_shift_counts"],
                imported.auxiliary_arrays["position_operator_wsvec_shift_counts"],
            )
            np.testing.assert_array_equal(
                loaded.auxiliary_arrays["position_operator_real_space_angstrom"],
                imported.auxiliary_arrays["position_operator_real_space_angstrom"],
            )
            np.testing.assert_array_equal(
                loaded.auxiliary_arrays["position_operator_r_vectors"],
                imported.auxiliary_arrays["position_operator_r_vectors"],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
