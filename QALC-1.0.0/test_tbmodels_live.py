"""Independent Wannier90 cross-checks using the TBmodels package.

The pinned source files are fetched by the dedicated GitHub Actions job.
These tests compare two readers/evaluators of the same Wannier90 data; they
are interoperability checks, not independent DFT or experimental validation.
"""

from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path

import numpy as np

from qalc_integrations import read_wannier90_hr


TBMODELS_AVAILABLE = importlib.util.find_spec("tbmodels") is not None


def _required_path(environment_name: str) -> Path:
    value = os.environ.get(environment_name)
    if not value:
        raise unittest.SkipTest(
            f"{environment_name} is supplied only in the dedicated TBmodels CI job"
        )
    path = Path(value)
    if not path.is_file():
        raise AssertionError(f"pinned reference file does not exist: {path}")
    return path


def _cross_check_model(
    *,
    qalc_model,
    tbmodels_model,
    points: tuple[tuple[float, float, float], ...],
    atol: float,
    rtol: float,
) -> tuple[float, float, float]:
    """Compare H(k), eigenvalues, and Hermiticity across both implementations."""
    maximum_matrix_abs_error = 0.0
    maximum_spectrum_abs_error = 0.0
    maximum_hermiticity_residual = 0.0

    for point_tuple in points:
        point = np.asarray(point_tuple, dtype=np.float64)
        qalc_matrix = np.asarray(
            qalc_model.bloch_hamiltonian(point),
            dtype=np.complex128,
        )
        # TBmodels convention 2 is the Wannier-gauge Hamiltonian convention
        # used for direct comparison of the seedname_hr.dat Fourier sum.
        external_matrix = np.asarray(
            tbmodels_model.hamilton(k=point.tolist(), convention=2),
            dtype=np.complex128,
        )
        if qalc_matrix.shape != external_matrix.shape:
            raise AssertionError(
                f"H(k) dimensions differ at k={point.tolist()}: "
                f"QALC {qalc_matrix.shape}, TBmodels {external_matrix.shape}"
            )

        difference = qalc_matrix - external_matrix
        matrix_error = float(np.max(np.abs(difference), initial=0.0))
        maximum_matrix_abs_error = max(maximum_matrix_abs_error, matrix_error)
        np.testing.assert_allclose(
            qalc_matrix,
            external_matrix,
            atol=atol,
            rtol=rtol,
            err_msg=f"H(k) differs between QALC and TBmodels at k={point.tolist()}",
        )

        qalc_eigenvalues = np.linalg.eigvalsh(qalc_matrix)
        external_eigenvalues = np.asarray(
            tbmodels_model.eigenval(k=point.tolist()),
            dtype=np.float64,
        )
        spectrum_error = float(
            np.max(np.abs(qalc_eigenvalues - external_eigenvalues), initial=0.0)
        )
        maximum_spectrum_abs_error = max(
            maximum_spectrum_abs_error,
            spectrum_error,
        )
        np.testing.assert_allclose(
            qalc_eigenvalues,
            external_eigenvalues,
            atol=atol,
            rtol=rtol,
            err_msg=f"eigenvalues differ between QALC and TBmodels at k={point.tolist()}",
        )

        scale = max(1.0, float(np.linalg.norm(qalc_matrix, ord="fro")))
        hermiticity_residual = float(
            np.linalg.norm(qalc_matrix - qalc_matrix.conj().T, ord="fro") / scale
        )
        maximum_hermiticity_residual = max(
            maximum_hermiticity_residual,
            hermiticity_residual,
        )
        if hermiticity_residual > 1.0e-10:
            raise AssertionError(
                f"QALC H(k) is not Hermitian at k={point.tolist()}: "
                f"relative residual={hermiticity_residual:.6g}"
            )

    return (
        maximum_matrix_abs_error,
        maximum_spectrum_abs_error,
        maximum_hermiticity_residual,
    )


@unittest.skipUnless(TBMODELS_AVAILABLE, "optional TBmodels package is not installed")
class TBmodelsSiliconCrossValidationTests(unittest.TestCase):
    """Compare QALC against TBmodels on a pinned official silicon HR dataset."""

    def test_silicon_hr_matrix_and_spectrum_match_tbmodels(self) -> None:
        import tbmodels

        hr_path = _required_path("QALC_WANNIER90_HR_FILE")
        qalc_model = read_wannier90_hr(hr_path)
        external_model = tbmodels.Model.from_wannier_files(hr_file=str(hr_path))

        self.assertEqual(qalc_model.num_wann, 8)
        self.assertEqual(qalc_model.nrpts, 93)
        self.assertEqual(int(external_model.size), 8)

        points = (
            (0.0, 0.0, 0.0),
            (0.125, 0.0, 0.0),
            (0.25, -0.25, 0.25),
            (0.137, -0.219, 0.071),
            (0.5, 0.0, 0.25),
            (-0.137, 0.219, -0.071),
        )
        matrix_error, spectrum_error, hermiticity_error = _cross_check_model(
            qalc_model=qalc_model,
            tbmodels_model=external_model,
            points=points,
            atol=2.0e-10,
            rtol=2.0e-10,
        )
        print(
            "TBmodels silicon cross-check: "
            f"points={len(points)}, bands=8, "
            f"max_matrix_abs_error_eV={matrix_error:.12g}, "
            f"max_spectrum_abs_error_eV={spectrum_error:.12g}, "
            f"max_relative_hermiticity_residual={hermiticity_error:.3g}"
        )
        self.assertLess(matrix_error, 2.0e-10)
        self.assertLess(spectrum_error, 2.0e-10)


@unittest.skipUnless(TBMODELS_AVAILABLE, "optional TBmodels package is not installed")
class TBmodelsCrI3WSVecCrossValidationTests(unittest.TestCase):
    """Compare the spin-orbit-coupled CrI3 HR+WSVEC model across two readers."""

    def test_cri3_hr_wsvec_matrix_and_spectrum_match_tbmodels(self) -> None:
        import tbmodels

        hr_path = _required_path("QALC_WANNIER90_CRI3_HR_FILE")
        wsvec_path = _required_path("QALC_WANNIER90_CRI3_WSVEC_FILE")
        qalc_model = read_wannier90_hr(
            hr_path,
            wsvec_path=wsvec_path,
        )
        external_model = tbmodels.Model.from_wannier_files(
            hr_file=str(hr_path),
            wsvec_file=str(wsvec_path),
        )

        self.assertEqual(qalc_model.num_wann, 56)
        self.assertEqual(qalc_model.nrpts, 83)
        self.assertTrue(qalc_model.ws_distance_enabled)
        self.assertEqual(int(external_model.size), 56)

        points = (
            (0.0, 0.0, 0.0),
            (1.0 / 3.0, 1.0 / 3.0, 0.0),
            (0.5, 0.0, 0.0),
            (0.137, -0.219, 0.071),
            (0.271, 0.193, 0.317),
            (-0.137, 0.219, -0.071),
        )
        matrix_error, spectrum_error, hermiticity_error = _cross_check_model(
            qalc_model=qalc_model,
            tbmodels_model=external_model,
            points=points,
            atol=1.0e-9,
            rtol=1.0e-10,
        )
        print(
            "TBmodels CrI3 HR+WSVEC cross-check: "
            f"points={len(points)}, spinor_wannier_functions=56, R_vectors=83, "
            f"max_matrix_abs_error_eV={matrix_error:.12g}, "
            f"max_spectrum_abs_error_eV={spectrum_error:.12g}, "
            f"max_relative_hermiticity_residual={hermiticity_error:.3g}"
        )
        self.assertLess(matrix_error, 1.0e-9)
        self.assertLess(spectrum_error, 1.0e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
