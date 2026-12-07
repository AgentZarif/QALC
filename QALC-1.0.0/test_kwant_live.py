"""Live integration tests against the real Kwant package.

These tests are skipped in the minimal QALC environment and run in the dedicated
CI job that installs Kwant from conda-forge.
"""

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
from qalc_integrations import from_kwant


KWANT_AVAILABLE = importlib.util.find_spec("kwant") is not None


@unittest.skipUnless(KWANT_AVAILABLE, "optional Kwant package is not installed")
class LiveKwantIntegrationTests(unittest.TestCase):
    def test_imports_real_finalized_chain_and_matches_analytic_spectrum(self) -> None:
        import kwant

        lattice = kwant.lattice.chain(norbs=1)
        builder = kwant.Builder()
        builder[lattice(0)] = 0.3
        builder[lattice(1)] = -0.2
        builder[lattice.neighbors()] = -1.0
        finalized = builder.finalized()

        imported = from_kwant(finalized, name="two-site Kwant chain")

        expected_matrix = np.asarray(
            [[0.3, -1.0], [-1.0, -0.2]],
            dtype=np.complex128,
        )
        expected_spectrum = np.linalg.eigvalsh(expected_matrix)
        actual_matrix = imported.hamiltonian.assemble(format="dense")
        actual_spectrum = imported.hamiltonian.eigenpairs(k=2).eigenvalues

        self.assertTrue(imported.validation.valid)
        self.assertEqual(imported.metadata["provider"], "Kwant")
        self.assertEqual(imported.metadata["orbitals_per_site"], [1, 1])
        np.testing.assert_allclose(actual_matrix, expected_matrix, atol=1e-13)
        np.testing.assert_allclose(actual_spectrum, expected_spectrum, atol=1e-12)
        self.assertEqual(imported.hamiltonian.dimension, 2)

    def test_cli_imports_real_finalized_system_from_factory(self) -> None:
        import kwant

        factory_source = """import kwant

def build_model():
    lattice = kwant.lattice.chain(norbs=1)
    builder = kwant.Builder()
    builder[lattice(0)] = 0.3
    builder[lattice(1)] = -0.2
    builder[lattice.neighbors()] = -1.0
    return builder.finalized()
"""
        lattice = kwant.lattice.chain(norbs=1)
        builder = kwant.Builder()
        builder[lattice(0)] = 0.3
        builder[lattice(1)] = -0.2
        builder[lattice.neighbors()] = -1.0
        expected = np.asarray([[0.3, -1.0], [-1.0, -0.2]], dtype=np.complex128)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factory = root / "kwant_factory.py"
            bundle = root / "kwant.qalc"
            factory.write_text(factory_source, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = qalc_cli.main([
                    "import",
                    "--provider", "kwant",
                    "--factory", f"{factory}:build_model",
                    "--output", str(bundle),
                ])
            self.assertEqual(exit_code, 0)
            imported = load_model_bundle(bundle)

        self.assertEqual(imported.metadata["provider"], "Kwant")
        self.assertEqual(imported.metadata["orbitals_per_site"], [1, 1])
        np.testing.assert_allclose(
            imported.hamiltonian.assemble(format="dense"),
            expected,
            atol=1e-13,
        )


    def test_real_kwant_multi_orbital_site_layout_is_retained(self) -> None:
        import kwant
        import tinyarray

        lattice = kwant.lattice.chain(norbs=2)
        builder = kwant.Builder()
        onsite = tinyarray.array([[0.1, 0.2], [0.2, -0.1]])
        hopping = tinyarray.array([[-1.0, 0.0], [0.0, -0.5]])
        builder[lattice(0)] = onsite
        builder[lattice(1)] = onsite
        builder[lattice.neighbors()] = hopping
        finalized = builder.finalized()

        imported = from_kwant(finalized)

        self.assertTrue(imported.validation.valid)
        self.assertEqual(imported.metadata["orbitals_per_site"], [2, 2])
        self.assertEqual(imported.hamiltonian.dimension, 4)
        self.assertEqual(
            imported.hamiltonian.assemble().shape,
            (4, 4),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
