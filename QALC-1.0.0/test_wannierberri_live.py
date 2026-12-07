"""Independent Fe spectral cross-check against WannierBerri 26.11.

Both engines read the exact same pinned Wannier90 combined TB file.  The
comparison is an interoperability/eigenvalue benchmark, not a DFT-accuracy
claim about the underlying Wannier model.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qalc_integrations import read_wannier90_tb


WANNIERBERRI_AVAILABLE = importlib.util.find_spec("wannierberri") is not None


def _read_kpoint_path(path: Path) -> np.ndarray:
    """Read and sample all segments in the matching Wannier90 .win path."""
    in_section = False
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.split("!")[0].split("#")[0].strip()
        lowered = line.lower()
        if lowered == "begin kpoint_path":
            if in_section:
                raise AssertionError("nested begin kpoint_path section")
            in_section = True
            continue
        if lowered == "end kpoint_path":
            if not in_section:
                raise AssertionError("end kpoint_path without matching begin")
            in_section = False
            break
        if not in_section or not line:
            continue
        fields = line.split()
        if len(fields) != 8:
            raise AssertionError(
                f"kpoint_path line {line_number} must have two labels and six coordinates"
            )
        try:
            start = np.asarray([float(x) for x in fields[1:4]], dtype=np.float64)
            end = np.asarray([float(x) for x in fields[5:8]], dtype=np.float64)
        except ValueError as exc:
            raise AssertionError(
                f"kpoint_path line {line_number} has invalid coordinates"
            ) from exc
        if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
            raise AssertionError(
                f"kpoint_path line {line_number} has non-finite coordinates"
            )
        segments.append((start, end))
    if not segments:
        raise AssertionError("no kpoint_path segments found in matching Fe.win file")

    sampled: list[np.ndarray] = []
    fractions = np.linspace(0.0, 1.0, 5)
    for segment_index, (start, end) in enumerate(segments):
        points = [(1.0 - t) * start + t * end for t in fractions]
        sampled.extend(points if segment_index == 0 else points[1:])
    result = np.asarray(sampled, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3:
        raise AssertionError("sampled Fe path does not have shape (nk, 3)")
    return result


def _assert_position_operators_match_wannierberri(
    case: unittest.TestCase,
    tb_path: Path,
    win_path: Path,
    *,
    expected_num_wann: int,
    expected_nrpts: int,
    material: str,
) -> None:
    """Compare all three position operators against WannierBerri for one model."""
    from wannierberri.data_K import get_data_k_class_from_system
    from wannierberri.grid import Grid
    from wannierberri.system import System_R

    qalc_tb = read_wannier90_tb(tb_path)
    case.assertEqual(qalc_tb.hamiltonian.num_wann, expected_num_wann)
    case.assertEqual(qalc_tb.hamiltonian.nrpts, expected_nrpts)
    kpoints = _read_kpoint_path(win_path)
    case.assertGreater(kpoints.shape[0], 1)
    case.assertEqual(kpoints.shape[1], 3)

    # Keep the upstream reader in the file's native convention II.
    # Its default convention-II -> convention-I conversion subtracts the
    # Wannier centres from the onsite diagonal; disabling that conversion
    # makes the raw matrix elements directly comparable to QALC's parser.
    reference_system = System_R.from_tb_dat(
        str(tb_path),
        silent=True,
        chk=False,
        berry=True,
        convention_II_to_I=False,
    )
    case.assertTrue(reference_system.has_R_mat("AA"))
    reference_r_vectors = np.asarray(reference_system.rvec.iRvec, dtype=np.int64)
    case.assertTrue(
        np.array_equal(qalc_tb.hamiltonian.r_vectors, reference_r_vectors),
        f"WannierBerri and QALC {material} position readers returned different R-vector orderings",
    )

    # QALC stores (R, Cartesian axis, row, column); WannierBerri stores
    # (R, row, column, Cartesian axis). Both represent convention-II AA_R.
    qalc_position_R = (
        qalc_tb.position_matrices_angstrom
        / qalc_tb.hamiltonian.degeneracies[:, None, None, None]
    ).transpose(0, 2, 3, 1)
    reference_position_R = np.asarray(
        reference_system.get_R_mat("AA"),
        dtype=np.complex128,
    )
    expected_shape = (
        expected_nrpts,
        expected_num_wann,
        expected_num_wann,
        3,
    )
    case.assertEqual(qalc_position_R.shape, expected_shape)
    case.assertEqual(reference_position_R.shape, expected_shape)
    maximum_real_space_error = float(
        np.max(np.abs(qalc_position_R - reference_position_R))
    )

    reference_grid = Grid(system=reference_system, NK=1, NKFFT=1)
    data_k_class = get_data_k_class_from_system(reference_system)
    # The default WannierBerri reader converts convention II to I by
    # subtracting the R=0 diagonal position vectors from AA_R.
    reference_system_i = System_R.from_tb_dat(
        str(tb_path),
        silent=True,
        chk=False,
        berry=True,
        convention_II_to_I=True,
    )
    reference_grid_i = Grid(system=reference_system_i, NK=1, NKFFT=1)
    qalc_centers = qalc_tb.wannier_centers_cart_angstrom()
    reference_centers = np.asarray(
        reference_system_i.wannier_centers_cart,
        dtype=np.float64,
    )
    case.assertEqual(qalc_centers.shape, (expected_num_wann, 3))
    case.assertEqual(reference_centers.shape, (expected_num_wann, 3))
    maximum_center_error = float(np.max(np.abs(qalc_centers - reference_centers)))

    maximum_raw_bloch_error = 0.0
    maximum_hermitian_bloch_error = 0.0
    maximum_convention_i_bloch_error = 0.0
    maximum_qalc_raw_hermiticity_residual = 0.0
    maximum_qalc_hermitian_residual = 0.0
    data_k_class_i = get_data_k_class_from_system(reference_system_i)
    for k_point in kpoints:
        qalc_position_k_raw = qalc_tb.position_operator_bloch(
            k_point,
            hermitian=False,
        )
        qalc_position_k = qalc_tb.position_operator_bloch(k_point)
        reference_data_k = data_k_class(
            system=reference_system,
            grid=reference_grid,
            dK=tuple(float(x) for x in k_point),
        )
        reference_position_k = np.asarray(
            reference_data_k.get_k_mat("AA", hermitian=False),
            dtype=np.complex128,
        )[0].transpose(2, 0, 1)

        raw_error = float(
            np.max(np.abs(qalc_position_k_raw - reference_position_k))
        )
        maximum_raw_bloch_error = max(maximum_raw_bloch_error, raw_error)

        reference_hermitian = np.asarray(
            reference_data_k.get_k_mat("AA", hermitian=True),
            dtype=np.complex128,
        )[0].transpose(2, 0, 1)
        hermitian_error = float(
            np.max(np.abs(qalc_position_k - reference_hermitian))
        )
        maximum_hermitian_bloch_error = max(
            maximum_hermitian_bloch_error,
            hermitian_error,
        )

        qalc_position_k_i = qalc_tb.position_operator_bloch(
            k_point,
            convention_ii_to_i=True,
        )
        reference_data_k_i = data_k_class_i(
            system=reference_system_i,
            grid=reference_grid_i,
            dK=tuple(float(x) for x in k_point),
        )
        reference_position_k_i = np.asarray(
            reference_data_k_i.get_k_mat("AA", hermitian=True),
            dtype=np.complex128,
        )[0].transpose(2, 0, 1)
        convention_i_error = float(
            np.max(np.abs(qalc_position_k_i - reference_position_k_i))
        )
        maximum_convention_i_bloch_error = max(
            maximum_convention_i_bloch_error,
            convention_i_error,
        )

        raw_residual = float(
            np.max(
                np.abs(
                    qalc_position_k_raw
                    - qalc_position_k_raw.swapaxes(1, 2).conj()
                )
            )
        )
        maximum_qalc_raw_hermiticity_residual = max(
            maximum_qalc_raw_hermiticity_residual,
            raw_residual,
        )
        projected_residual = float(
            np.max(
                np.abs(
                    qalc_position_k
                    - qalc_position_k.swapaxes(1, 2).conj()
                )
            )
        )
        maximum_qalc_hermitian_residual = max(
            maximum_qalc_hermitian_residual,
            projected_residual,
        )

    print(
        f"Independent {material} position-operator check (convention II): "
        f"bands={expected_num_wann}, R_vectors={expected_nrpts}, "
        f"k_points={len(kpoints)}, "
        f"max_real_space_error_A={maximum_real_space_error:.12g}, "
        f"max_raw_bloch_error_A={maximum_raw_bloch_error:.12g}, "
        f"max_hermitian_bloch_error_A={maximum_hermitian_bloch_error:.12g}, "
        f"max_center_error_A={maximum_center_error:.12g}, "
        f"max_convention_i_bloch_error_A={maximum_convention_i_bloch_error:.12g}, "
        f"max_raw_hermiticity_residual_A={maximum_qalc_raw_hermiticity_residual:.12g}, "
        f"max_projected_hermiticity_residual_A={maximum_qalc_hermitian_residual:.12g}"
    )
    case.assertLess(maximum_real_space_error, 1.0e-12)
    case.assertLess(maximum_raw_bloch_error, 1.0e-10)
    case.assertLess(maximum_hermitian_bloch_error, 1.0e-10)
    case.assertLess(maximum_center_error, 1.0e-10)
    case.assertLess(maximum_convention_i_bloch_error, 1.0e-10)
    case.assertLess(maximum_qalc_hermitian_residual, 1.0e-12)


@unittest.skipUnless(
    WANNIERBERRI_AVAILABLE,
    "optional WannierBerri package is not installed",
)
class LiveWannierBerriFeReferenceTests(unittest.TestCase):
    """Compare QALC and WannierBerri on one identical real Fe TB model."""

    @classmethod
    def setUpClass(cls) -> None:
        tb_value = os.environ.get("QALC_WANNIER90_FE_TB_FILE")
        win_value = os.environ.get("QALC_WANNIER90_FE_WIN_FILE")
        if not tb_value or not win_value:
            raise unittest.SkipTest(
                "pinned Fe TB and .win inputs are supplied only in the dedicated CI job"
            )
        cls.tb_path = Path(tb_value)
        cls.win_path = Path(win_value)
        for path in (cls.tb_path, cls.win_path):
            if not path.is_file():
                raise AssertionError(f"pinned Fe reference file does not exist: {path}")

    def test_fe_position_operators_match_wannierberri_in_convention_ii(self) -> None:
        _assert_position_operators_match_wannierberri(
            self,
            self.tb_path,
            self.win_path,
            expected_num_wann=18,
            expected_nrpts=27,
            material="Fe",
        )

    def test_fe_band_energies_match_wannierberri_on_matching_path(self) -> None:
        from wannierberri.evaluate_k import evaluate_k
        from wannierberri.calculators.tabulate import Energy
        from wannierberri.grid import Grid
        from wannierberri.data_K import get_data_k_class_from_system
        from wannierberri.system import System_R

        qalc_tb = read_wannier90_tb(self.tb_path)
        self.assertEqual(qalc_tb.hamiltonian.num_wann, 18)
        kpoints = _read_kpoint_path(self.win_path)
        self.assertEqual(kpoints.shape, (37, 3))

        # System_R.from_tb_dat is WannierBerri's independent combined-TB reader.
        # Its default convention-II to convention-I transformation is a basis
        # gauge change and must not change the band energies.
        reference_system = System_R.from_tb_dat(
            str(self.tb_path),
            silent=True,
            chk=False,
        )
        self.assertEqual(reference_system.num_wann, 18)

        qalc_weighted_hoppings = (
            qalc_tb.hamiltonian.hopping_matrices
            / qalc_tb.hamiltonian.degeneracies[:, None, None]
        )
        reference_weighted_hoppings = np.asarray(
            reference_system.get_R_mat("Ham"), dtype=np.complex128
        )
        reference_r_vectors = np.asarray(reference_system.rvec.iRvec, dtype=np.int64)
        same_r_order = np.array_equal(
            qalc_tb.hamiltonian.r_vectors, reference_r_vectors
        )
        self.assertTrue(
            same_r_order,
            "WannierBerri and QALC readers returned different R-vector orderings",
        )
        real_space_error = float(
            np.max(np.abs(qalc_weighted_hoppings - reference_weighted_hoppings))
        )

        maximum_error = 0.0
        maximum_hermiticity_residual = 0.0
        maximum_bloch_matrix_error = 0.0
        maximum_default_grouped_energy_difference = 0.0
        maximum_data_k_matrix_error = 0.0
        maximum_data_k_vs_evaluate_error = 0.0
        for index, k_point in enumerate(kpoints):
            qalc_matrix = qalc_tb.hamiltonian.bloch_hamiltonian(k_point)
            reference_direct_matrix = np.einsum(
                "r,rij->ij",
                np.exp(2.0j * np.pi * (reference_r_vectors @ k_point)),
                reference_weighted_hoppings,
                optimize=True,
            )
            maximum_bloch_matrix_error = max(
                maximum_bloch_matrix_error,
                float(np.max(np.abs(qalc_matrix - reference_direct_matrix))),
            )
            hermiticity_residual = float(
                np.max(np.abs(qalc_matrix - qalc_matrix.conj().T))
            )
            maximum_hermiticity_residual = max(
                maximum_hermiticity_residual, hermiticity_residual
            )
            # WannierBerri's reference interpolation explicitly requests
            # hermitian=True, i.e. it averages H(k) with H(k)^dagger.
            qalc_hermitian = 0.5 * (qalc_matrix + qalc_matrix.conj().T)
            qalc_bands = np.linalg.eigvalsh(qalc_hermitian)
            # Reproduce evaluate_k's Data_K construction explicitly so a
            # discrepancy can be attributed to the grid/data layer.
            reference_grid = Grid(system=reference_system, NK=1, NKFFT=1)
            data_k_class = get_data_k_class_from_system(reference_system)
            reference_data_k = data_k_class(
                system=reference_system,
                grid=reference_grid,
                dK=tuple(float(x) for x in k_point),
            )
            data_k_matrix = np.asarray(reference_data_k.HH_K).reshape(18, 18)
            maximum_data_k_matrix_error = max(
                maximum_data_k_matrix_error,
                float(np.max(np.abs(data_k_matrix - reference_direct_matrix))),
            )
            # WannierBerri's default Energy tabulator groups bands closer
            # than degen_thresh (default 1e-4 eV) and reports the group
            # average. Set the threshold to zero for a raw eigenvalue check.
            raw_energy_result = evaluate_k(
                system=reference_system,
                k=tuple(float(x) for x in k_point),
                calculators={"raw_energy": Energy(degen_thresh=0.0)},
                return_single_as_dict=True,
            )
            reference_bands = np.asarray(
                raw_energy_result["raw_energy"].data[0],
                dtype=np.float64,
            ).reshape(-1)
            default_reference_bands = np.asarray(
                evaluate_k(
                    system=reference_system,
                    k=tuple(float(x) for x in k_point),
                    quantities=["energy"],
                ),
                dtype=np.float64,
            ).reshape(-1)
            maximum_default_grouped_energy_difference = max(
                maximum_default_grouped_energy_difference,
                float(np.max(np.abs(default_reference_bands - reference_bands))),
            )
            data_k_bands = np.linalg.eigvalsh(
                0.5 * (data_k_matrix + data_k_matrix.conj().T)
            )
            maximum_data_k_vs_evaluate_error = max(
                maximum_data_k_vs_evaluate_error,
                float(np.max(np.abs(data_k_bands - reference_bands))),
            )
            self.assertEqual(
                reference_bands.shape,
                (18,),
                msg=f"WannierBerri returned an unexpected spectrum at k index {index}",
            )
            self.assertTrue(np.all(np.isfinite(reference_bands)))
            point_error = float(np.max(np.abs(qalc_bands - reference_bands)))
            maximum_error = max(maximum_error, point_error)
        print(
            "Independent Fe TB spectrum: "
            f"bands=18, k_points={len(kpoints)}, "
            f"max_abs_energy_error_eV={maximum_error:.12g}, "
            f"max_raw_hermiticity_residual_eV={maximum_hermiticity_residual:.12g}, "
            f"max_real_space_matrix_error_eV={real_space_error:.12g}, "
            f"max_bloch_matrix_error_eV={maximum_bloch_matrix_error:.12g}, "
            f"max_Data_K_eigenspectrum_error_eV={maximum_data_k_vs_evaluate_error:.12g}, "
            f"max_default_degeneracy_group_average_shift_eV={maximum_default_grouped_energy_difference:.12g}"
        )
        self.assertLess(real_space_error, 1.0e-12)
        self.assertLess(maximum_bloch_matrix_error, 1.0e-10)
        self.assertLess(maximum_data_k_matrix_error, 1.0e-10)
        self.assertLess(maximum_hermiticity_residual, 1.0e-10)
        self.assertLess(maximum_data_k_vs_evaluate_error, 5.0e-7)
        self.assertLess(
            maximum_error,
            5.0e-7,
            msg=(
                "QALC and WannierBerri disagree on the pinned Fe combined-TB "
                f"spectrum; maximum absolute error was {maximum_error:.6g} eV"
            ),
        )


@unittest.skipUnless(
    WANNIERBERRI_AVAILABLE,
    "optional WannierBerri package is not installed",
)
class LiveWannierBerriTeReferenceTests(unittest.TestCase):
    """Compare QALC's Te position operators with WannierBerri 26.11."""

    @classmethod
    def setUpClass(cls) -> None:
        tb_value = os.environ.get("QALC_WANNIER90_TE_TB_FILE")
        win_value = os.environ.get("QALC_WANNIER90_TE_WIN_FILE")
        if not tb_value or not win_value:
            raise unittest.SkipTest(
                "pinned Te TB and .win inputs are supplied only in the dedicated CI job"
            )
        cls.tb_path = Path(tb_value)
        cls.win_path = Path(win_value)
        for path in (cls.tb_path, cls.win_path):
            if not path.is_file():
                raise AssertionError(f"pinned Te reference file does not exist: {path}")

    def test_te_position_operators_match_wannierberri_in_convention_ii(self) -> None:
        _assert_position_operators_match_wannierberri(
            self,
            self.tb_path,
            self.win_path,
            expected_num_wann=24,
            expected_nrpts=195,
            material="Te",
        )

    def test_te_bundle_roundtrip_preserves_real_position_arrays(self) -> None:
        from qalc_bundle import load_model_bundle, save_model_bundle

        qalc_tb = read_wannier90_tb(self.tb_path)
        self.assertEqual(qalc_tb.hamiltonian.num_wann, 24)
        self.assertEqual(qalc_tb.hamiltonian.nrpts, 195)
        imported = qalc_tb.to_qalc([0.0, 0.0, 0.0])

        with tempfile.TemporaryDirectory() as temporary:
            bundle_path = Path(temporary) / "te-real-material.qalc"
            save_model_bundle(imported, bundle_path)
            self.assertTrue(bundle_path.is_file())
            loaded = load_model_bundle(bundle_path)

            self.assertEqual(loaded.metadata["source_format"], "seedname_tb.dat")
            self.assertEqual(
                loaded.metadata["position_operator"]["source_convention"],
                "Wannier90 convention II",
            )
            self.assertEqual(
                loaded.metadata["position_operator"]["length_unit"],
                "Angstrom",
            )
            np.testing.assert_allclose(
                loaded.metadata["lattice_vectors_cartesian_angstrom"],
                qalc_tb.lattice_vectors_angstrom,
                atol=0.0,
            )
            np.testing.assert_array_equal(
                loaded.auxiliary_arrays["position_operator_real_space_angstrom"],
                qalc_tb.position_matrices_angstrom,
            )
            np.testing.assert_array_equal(
                loaded.auxiliary_arrays["position_operator_r_vectors"],
                qalc_tb.hamiltonian.r_vectors,
            )
            np.testing.assert_allclose(
                loaded.hamiltonian.assemble(format="dense"),
                imported.hamiltonian.assemble(format="dense"),
                rtol=0.0,
                atol=1.0e-13,
            )

            roundtrip_bloch = (
                loaded.auxiliary_arrays["position_operator_real_space_angstrom"]
                / qalc_tb.hamiltonian.degeneracies[:, None, None, None]
            )
            self.assertEqual(roundtrip_bloch.shape, (195, 3, 24, 24))
            print(
                "Real Te QALC bundle round-trip: "
                f"bundle_bytes={bundle_path.stat().st_size}, "
                f"position_array_shape={roundtrip_bloch.shape}, "
                f"position_array_bytes={roundtrip_bloch.nbytes}, "
                f"hamiltonian_dimension={loaded.hamiltonian.dimension}"
            )

    def test_te_band_energies_match_wannierberri_on_matching_path(self) -> None:
        from wannierberri.data_K import get_data_k_class_from_system
        from wannierberri.grid import Grid
        from wannierberri.system import System_R

        qalc_tb = read_wannier90_tb(self.tb_path)
        self.assertEqual(qalc_tb.hamiltonian.num_wann, 24)
        self.assertEqual(qalc_tb.hamiltonian.nrpts, 195)
        kpoints = _read_kpoint_path(self.win_path)
        self.assertEqual(kpoints.shape, (37, 3))

        # Both readers consume the same pinned spinor-enabled Te combined-TB file.
        reference_system = System_R.from_tb_dat(
            str(self.tb_path),
            silent=True,
            chk=False,
        )
        self.assertEqual(reference_system.num_wann, 24)
        reference_r_vectors = np.asarray(reference_system.rvec.iRvec, dtype=np.int64)
        self.assertTrue(np.array_equal(qalc_tb.hamiltonian.r_vectors, reference_r_vectors))

        qalc_weighted_hoppings = (
            qalc_tb.hamiltonian.hopping_matrices
            / qalc_tb.hamiltonian.degeneracies[:, None, None]
        )
        reference_weighted_hoppings = np.asarray(
            reference_system.get_R_mat("Ham"),
            dtype=np.complex128,
        )
        real_space_error = float(
            np.max(np.abs(qalc_weighted_hoppings - reference_weighted_hoppings))
        )

        reference_grid = Grid(system=reference_system, NK=1, NKFFT=1)
        data_k_class = get_data_k_class_from_system(reference_system)
        maximum_bloch_matrix_error = 0.0
        maximum_energy_error = 0.0
        maximum_reference_hermiticity_residual = 0.0
        for index, k_point in enumerate(kpoints):
            qalc_matrix = qalc_tb.hamiltonian.bloch_hamiltonian(k_point)
            reference_data_k = data_k_class(
                system=reference_system,
                grid=reference_grid,
                dK=tuple(float(x) for x in k_point),
            )
            reference_matrix = np.asarray(
                reference_data_k.HH_K,
                dtype=np.complex128,
            ).reshape(24, 24)
            maximum_bloch_matrix_error = max(
                maximum_bloch_matrix_error,
                float(np.max(np.abs(qalc_matrix - reference_matrix))),
            )
            maximum_reference_hermiticity_residual = max(
                maximum_reference_hermiticity_residual,
                float(np.max(np.abs(reference_matrix - reference_matrix.conj().T))),
            )
            qalc_hermitian = 0.5 * (qalc_matrix + qalc_matrix.conj().T)
            reference_hermitian = 0.5 * (
                reference_matrix + reference_matrix.conj().T
            )
            qalc_bands = np.linalg.eigvalsh(qalc_hermitian)
            reference_bands = np.linalg.eigvalsh(reference_hermitian)
            point_error = float(np.max(np.abs(qalc_bands - reference_bands)))
            maximum_energy_error = max(maximum_energy_error, point_error)
            self.assertTrue(
                np.all(np.isfinite(reference_bands)),
                msg=f"WannierBerri returned non-finite Te bands at k index {index}",
            )

        print(
            "Independent Te TB spectrum: "
            f"bands=24, R_vectors=195, k_points={len(kpoints)}, "
            f"max_real_space_matrix_error_eV={real_space_error:.12g}, "
            f"max_bloch_matrix_error_eV={maximum_bloch_matrix_error:.12g}, "
            f"max_band_energy_error_eV={maximum_energy_error:.12g}, "
            f"max_reference_hermiticity_residual_eV={maximum_reference_hermiticity_residual:.12g}"
        )
        self.assertLess(real_space_error, 1.0e-12)
        self.assertLess(maximum_bloch_matrix_error, 1.0e-10)
        self.assertLess(maximum_energy_error, 5.0e-7)
        self.assertLess(maximum_reference_hermiticity_residual, 1.0e-10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
