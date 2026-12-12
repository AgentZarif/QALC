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
from qalc_bundle import load_model_bundle, save_model_bundle
from qalc_integrations import from_pythtb, reconstruct_pythtb_model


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

    def test_numeric_source_snapshot_round_trip_and_new_k_evaluation(self) -> None:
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

        import_k = np.asarray([0.237], dtype=np.float64)
        imported = from_pythtb(model, k_point=import_k)
        snapshot = imported.metadata["source_model_snapshot"]
        self.assertEqual(snapshot["format"], "qalc-pythtb-tbmodel")
        self.assertEqual(snapshot["status"], "serialized")
        self.assertIn("pythtb_onsite_energies", imported.auxiliary_arrays)
        self.assertIn("pythtb_hopping_amplitudes", imported.auxiliary_arrays)

        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / "pythtb.qalc"
            save_model_bundle(imported, bundle)
            reopened = load_model_bundle(bundle)

            restored = reconstruct_pythtb_model(reopened)
            new_k = np.asarray([0.125], dtype=np.float64)
            direct = model.hamiltonian(
                k_pts=new_k.reshape(1, -1),
                flatten_spin_axis=True,
            )[0]
            rebuilt = restored.hamiltonian(
                k_pts=new_k.reshape(1, -1),
                flatten_spin_axis=True,
            )[0]
            np.testing.assert_allclose(rebuilt, direct, rtol=0.0, atol=1e-13)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = qalc_cli.main([
                    "evaluate",
                    str(bundle),
                    "--k-point",
                    "0.125",
                    "--eigenpairs",
                    "2",
                ])
            self.assertEqual(exit_code, 0)
            report = json.loads(output.getvalue())

        self.assertEqual(
            report["evaluation_mode"],
            "reconstructed_source_model_at_k_point",
        )
        self.assertEqual(report["k_point_reduced"], [0.125])
        np.testing.assert_allclose(
            report["eigensolver"]["eigenvalues"],
            np.linalg.eigvalsh(direct),
            atol=1e-12,
        )
        self.assertLess(max(report["eigensolver"]["residuals"]), 1e-12)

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

        self.assertEqual(imported.metadata["provider"], "PythTB")
        self.assertEqual(imported.metadata["source_geometry"]["periodic_directions"], [0])
        np.testing.assert_allclose(
            imported.hamiltonian.assemble(format="dense"),
            expected,
            atol=1e-13,
        )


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
        np.testing.assert_allclose(imported_matrix, direct_matrix, atol=1e-13)


if __name__ == "__main__":
    unittest.main(verbosity=2)
