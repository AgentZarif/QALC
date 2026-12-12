"""Live integration tests against real PythTB 2.x tight-binding models."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import qalc_cli
from qalc_bundle import load_model_bundle
from qalc_integrations import IntegrationError, from_pythtb, reconstruct_pythtb_model


PYTH_TB_AVAILABLE = importlib.util.find_spec("pythtb") is not None


@unittest.skipUnless(PYTH_TB_AVAILABLE, "optional PythTB package is not installed")
class LivePythTBIntegrationTests(unittest.TestCase):
    def test_imports_periodic_model_with_orbital_position_bloch_phases(self) -> None:
        from pythtb import Lattice, TBModel

        lattice = Lattice(
            lat_vecs=[[1.0]],
            orb_vecs=[[0.0], [0.5]],
            periodic_dirs=[0],
        )
        model = TBModel(lattice=lattice, spinful=False)
        model.set_onsite([0.2, -0.1])
        model.set_hop(-0.7, 0, 1, [0])
        model.set_hop(0.25, 0, 1, [1])

        k_point = np.asarray([0.237], dtype=np.float64)
        direct_matrix = model.hamiltonian(
            k_pts=k_point.reshape(1, -1),
            flatten_spin_axis=True,
        )[0]
        imported = from_pythtb(model, k_point=k_point)
        imported_matrix = imported.hamiltonian.assemble(format="dense")
        imported_spectrum = imported.hamiltonian.eigenpairs(k=2).eigenvalues

        self.assertTrue(imported.validation.valid)
        self.assertEqual(imported.metadata["provider"], "PythTB")
        self.assertEqual(imported.metadata["k_point_reduced"], [0.237])
        self.assertIn("convention I", imported.metadata["bloch_convention"])
        geometry = imported.metadata["source_geometry"]
        np.testing.assert_allclose(
            geometry["lattice_vectors_cartesian"],
            np.asarray([[1.0]]),
            atol=0.0,
        )
        np.testing.assert_allclose(
            geometry["orbital_positions_reduced"],
            np.asarray([[0.0], [0.5]]),
            atol=0.0,
        )
        self.assertEqual(geometry["periodic_directions"], [0])
        self.assertEqual(geometry["orbitals_per_unit_cell"], 2)
        self.assertFalse(geometry["spinful"])
        np.testing.assert_allclose(imported_matrix, direct_matrix, atol=1e-13)
        np.testing.assert_allclose(
            imported_spectrum,
            np.linalg.eigvalsh(direct_matrix),
            atol=1e-12,
        )
        self.assertEqual(imported.metadata["source_model_snapshot"]["status"], "serialized")
        reconstructed = reconstruct_pythtb_model(imported)
        for point in (0.0, 0.113, 0.5):
            expected_at_k = model.hamiltonian(
                k_pts=np.asarray([[point]], dtype=np.float64),
                flatten_spin_axis=True,
            )[0]
            actual_at_k = reconstructed.hamiltonian(
                k_pts=np.asarray([[point]], dtype=np.float64),
                flatten_spin_axis=True,
            )[0]
            np.testing.assert_allclose(actual_at_k, expected_at_k, atol=1e-13)

    def test_imports_finite_model_and_preserves_provider_matrix(self) -> None:
        from pythtb import Lattice, TBModel

        lattice = Lattice(
            lat_vecs=[[1.0]],
            orb_vecs=[[0.0], [0.5]],
            periodic_dirs=[],
        )
        model = TBModel(lattice=lattice, spinful=False)
        model.set_onsite([0.4, -0.2])
        model.set_hop(-0.6, 0, 1)

        direct_matrix = model.hamiltonian(flatten_spin_axis=True)
        imported = from_pythtb(model)
        imported_matrix = imported.hamiltonian.assemble(format="dense")

        self.assertTrue(imported.validation.valid)
        self.assertIsNone(imported.metadata["k_point_reduced"])
        self.assertEqual(imported.metadata["source_geometry"]["periodic_directions"], [])
        np.testing.assert_allclose(imported_matrix, direct_matrix, atol=1e-13)
        reconstructed = reconstruct_pythtb_model(imported)
        np.testing.assert_allclose(
            reconstructed.hamiltonian(flatten_spin_axis=True),
            direct_matrix,
            atol=1e-13,
        )

    def test_cli_imports_real_periodic_model_from_factory(self) -> None:
        from pythtb import Lattice, TBModel

        lattice = Lattice(
            lat_vecs=[[1.0]],
            orb_vecs=[[0.0], [0.5]],
            periodic_dirs=[0],
        )
        expected_model = TBModel(lattice=lattice, spinful=False)
        expected_model.set_onsite("mass", ind_i=0)
        expected_model.set_onsite(-0.1, ind_i=1)
        expected_model.set_hop(-0.7, 0, 1, [0])
        expected_model.set_hop(0.25, 0, 1, [1])
        k_point = np.asarray([0.237], dtype=np.float64)
        expected = expected_model.hamiltonian(
            k_pts=k_point.reshape(1, -1),
            flatten_spin_axis=True,
            mass=0.2,
        )[0]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factory = Path(__file__).resolve().parent / "examples" / "pythtb_cli_factory.py"
            bundle = root / "pythtb.qalc"
            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = qalc_cli.main([
                    "import",
                    "--provider", "pythtb",
                    "--factory", f"{factory}:build_model",
                    "--k-point", "0.237",
                    "--params", '{"mass": 0.2}',
                    "--output", str(bundle),
                ])
            self.assertEqual(exit_code, 0)
            imported = load_model_bundle(bundle)
            evaluation_output = io.StringIO()
            with contextlib.redirect_stdout(evaluation_output):
                evaluate_code = qalc_cli.main([
                    "evaluate", str(bundle),
                    "--k-point", "0.431",
                    "--eigenpairs", "2",
                ])
            self.assertEqual(evaluate_code, 0)
            evaluation = json.loads(evaluation_output.getvalue())

        self.assertEqual(imported.metadata["provider"], "PythTB")
        self.assertEqual(imported.metadata["source_geometry"]["periodic_directions"], [0])
        self.assertEqual(imported.metadata["source_model_snapshot"]["status"], "serialized")
        reconstructed = reconstruct_pythtb_model(imported)
        actual_other_k = reconstructed.hamiltonian(
            k_pts=np.asarray([[0.431]], dtype=np.float64),
            flatten_spin_axis=True,
        )[0]
        expected_other_k = expected_model.hamiltonian(
            k_pts=np.asarray([[0.431]], dtype=np.float64),
            flatten_spin_axis=True,
            mass=0.2,
        )[0]
        np.testing.assert_allclose(actual_other_k, expected_other_k, atol=1e-13)
        np.testing.assert_allclose(
            imported.hamiltonian.assemble(format="dense"),
            expected,
            atol=1e-13,
        )
        expected_eigenvalues = np.linalg.eigvalsh(expected_other_k)
        np.testing.assert_allclose(
            evaluation["eigensolver"]["eigenvalues"],
            expected_eigenvalues,
            atol=1e-12,
        )
        self.assertEqual(
            evaluation["evaluation_mode"],
            "reconstructed_source_model_at_k_point",
        )


    def test_reconstructor_rejects_noninteger_periodic_directions(self) -> None:
        from pythtb import Lattice, TBModel

        lattice = Lattice(
            lat_vecs=[[1.0]],
            orb_vecs=[[0.0]],
            periodic_dirs=[0],
        )
        model = TBModel(lattice=lattice, spinful=False)
        model.set_onsite([0.2])
        imported = from_pythtb(model, k_point=[0.125])

        for invalid in ([0.8], [True], ["0"]):
            with self.subTest(periodic_directions=invalid):
                imported.metadata["source_geometry"]["periodic_directions"] = invalid
                with self.assertRaisesRegex(
                    IntegrationError,
                    "periodic_directions must contain only integer indices",
                ):
                    reconstruct_pythtb_model(imported)
        imported.metadata["source_geometry"]["periodic_directions"] = [0]
        self.assertEqual(reconstruct_pythtb_model(imported).dim_k, 1)

    def test_reconstructs_mixed_open_periodic_geometry(self) -> None:
        from pythtb import Lattice, TBModel

        lattice = Lattice(
            lat_vecs=[[1.0, 0.0], [0.0, 1.0]],
            orb_vecs=[[0.0, 0.0], [0.5, 0.5]],
            periodic_dirs=[1],
        )
        model = TBModel(lattice=lattice, spinful=False)
        model.set_onsite([0.1, -0.2])
        model.set_hop(-0.35, 0, 1, [0, 0])
        model.set_hop(0.22, 0, 1, [0, 1])

        imported = from_pythtb(model, k_point=[0.273])
        self.assertEqual(imported.metadata["source_model_snapshot"]["status"], "serialized")
        vectors = imported.auxiliary_arrays["pythtb_hopping_lattice_vectors"]
        self.assertEqual(vectors.shape, (2, 2))
        self.assertTrue(np.all(vectors[:, 0] == 0))

        reconstructed = reconstruct_pythtb_model(imported)
        for point in (0.0, 0.273, 0.5):
            expected_at_k = model.hamiltonian(
                k_pts=np.asarray([[point]], dtype=np.float64),
                flatten_spin_axis=True,
            )[0]
            actual_at_k = reconstructed.hamiltonian(
                k_pts=np.asarray([[point]], dtype=np.float64),
                flatten_spin_axis=True,
            )[0]
            np.testing.assert_allclose(actual_at_k, expected_at_k, atol=1e-13)

    def test_reconstructs_spinful_model_with_matrix_hoppings(self) -> None:
        from pythtb import Lattice, TBModel

        lattice = Lattice(
            lat_vecs=[[1.0]],
            orb_vecs=[[0.0], [0.5]],
            periodic_dirs=[0],
        )
        model = TBModel(lattice=lattice, spinful=True)
        onsite = np.asarray([
            [[0.2, 0.05j], [-0.05j, -0.1]],
            [[-0.3, 0.02], [0.02, 0.15]],
        ], dtype=np.complex128)
        hopping = np.asarray([
            [-0.4, 0.03j],
            [0.03j, -0.2],
        ], dtype=np.complex128)
        model.set_onsite(onsite)
        model.set_hop(hopping, 0, 1, [1])

        imported = from_pythtb(model, k_point=[0.217])
        self.assertTrue(imported.validation.valid)
        self.assertEqual(imported.metadata["source_model_snapshot"]["status"], "serialized")
        self.assertEqual(
            imported.auxiliary_arrays["pythtb_hopping_amplitudes"].shape,
            (1, 2, 2),
        )
        reconstructed = reconstruct_pythtb_model(imported)
        for point in (0.0, 0.217, 0.5):
            expected_at_k = model.hamiltonian(
                k_pts=np.asarray([[point]], dtype=np.float64),
                flatten_spin_axis=True,
            )[0]
            actual_at_k = reconstructed.hamiltonian(
                k_pts=np.asarray([[point]], dtype=np.float64),
                flatten_spin_axis=True,
            )[0]
            np.testing.assert_allclose(actual_at_k, expected_at_k, atol=1e-13)

    def test_reconstructs_position_operator_diagonal_assumption_flag(self) -> None:
        from pythtb import Lattice, TBModel

        lattice = Lattice(
            lat_vecs=[[1.0]],
            orb_vecs=[[0.0], [0.5]],
            periodic_dirs=[],
        )
        model = TBModel(lattice=lattice, spinful=False)
        model.set_onsite([0.1, -0.2])
        model.set_hop(-0.3, 0, 1)
        model.assume_position_operator_diagonal = False

        imported = from_pythtb(model)
        self.assertFalse(
            imported.metadata["source_model_snapshot"]["assume_position_operator_diagonal"]
        )
        reconstructed = reconstruct_pythtb_model(imported)
        self.assertFalse(reconstructed.assume_position_operator_diagonal)

    def test_imports_parameterized_pythtb_model_at_scalar_parameter(self) -> None:
        from pythtb import Lattice, TBModel

        lattice = Lattice(
            lat_vecs=[[1.0]],
            orb_vecs=[[0.0]],
            periodic_dirs=[0],
        )
        model = TBModel(lattice=lattice, spinful=False)
        model.set_onsite("mass", ind_i=0)
        model.set_hop(-0.5, 0, 0, [1])

        k_point = np.asarray([0.125], dtype=np.float64)
        direct_matrix = model.hamiltonian(
            k_pts=k_point.reshape(1, -1),
            flatten_spin_axis=True,
            mass=0.35,
        )[0]
        imported = from_pythtb(model, k_point=k_point, params={"mass": 0.35})
        imported_matrix = imported.hamiltonian.assemble(format="dense")

        self.assertEqual(imported.metadata["parameters"], {"mass": 0.35})
        self.assertEqual(imported.metadata["source_model_snapshot"]["status"], "serialized")
        reconstructed = reconstruct_pythtb_model(imported)
        for point in (0.125, 0.25, 0.375):
            expected_at_k = model.hamiltonian(
                k_pts=np.asarray([[point]], dtype=np.float64),
                flatten_spin_axis=True,
                mass=0.35,
            )[0]
            actual_at_k = reconstructed.hamiltonian(
                k_pts=np.asarray([[point]], dtype=np.float64),
                flatten_spin_axis=True,
            )[0]
            np.testing.assert_allclose(actual_at_k, expected_at_k, atol=1e-13)
        np.testing.assert_allclose(imported_matrix, direct_matrix, atol=1e-13)


if __name__ == "__main__":
    unittest.main(verbosity=2)
