"""Live integration tests against real PythTB 2.x tight-binding models."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

import qalc_cli
from qalc_bundle import load_model_bundle
from qalc_integrations import from_pythtb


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

        factory_source = """from pythtb import Lattice, TBModel

def build_model():
    lattice = Lattice(
        lat_vecs=[[1.0]],
        orb_vecs=[[0.0], [0.5]],
        periodic_dirs=[0],
    )
    model = TBModel(lattice=lattice, spinful=False)
    model.set_onsite([0.2, -0.1])
    model.set_hop(-0.7, 0, 1, [0])
    model.set_hop(0.25, 0, 1, [1])
    return model
"""
        lattice = Lattice(
            lat_vecs=[[1.0]],
            orb_vecs=[[0.0], [0.5]],
            periodic_dirs=[0],
        )
        expected_model = TBModel(lattice=lattice, spinful=False)
        expected_model.set_onsite([0.2, -0.1])
        expected_model.set_hop(-0.7, 0, 1, [0])
        expected_model.set_hop(0.25, 0, 1, [1])
        k_point = np.asarray([0.237], dtype=np.float64)
        expected = expected_model.hamiltonian(
            k_pts=k_point.reshape(1, -1),
            flatten_spin_axis=True,
        )[0]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factory = root / "pythtb_factory.py"
            bundle = root / "pythtb.qalc"
            factory.write_text(factory_source, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = qalc_cli.main([
                    "import",
                    "--provider", "pythtb",
                    "--factory", f"{factory}:build_model",
                    "--k-point", "0.237",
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
