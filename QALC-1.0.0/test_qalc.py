"""Unified QALC acceptance suite: all stage-specific regression modules, Stage 7 API/figure tests, and Stage 13–20 research audits.

Run from the project directory with: python test_qalc.py
The suite returns a nonzero exit code whenever an implemented regression fails.
"""

from __future__ import annotations

import csv
import json
import math
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

import test_stage3
import test_topology
import test_spinful
import test_stage6
import test_surface_topology
import test_hamiltonian
import test_modeling
import test_manybody
import test_quimb_dmrg
import test_basis
import test_physics
import test_symmetry
import test_bdg
import test_superconducting_topology
import test_class_d
import test_statistics
import test_transfer_matrix
import test_scattering
import test_kitaev_invariants
import test_kitaev_invariant_grid
import test_kitaev_riccati
import test_kitaev_scattering
import test_anderson_perturbation
import test_integrations
import test_bundle
import test_kwant_live
import test_real_wannier90
import test_pythtb_live
import test_cli
import test_superatom_integration
import test_scientific_artifacts
import test_artifact_store
import test_experiment_ingestion
import test_project_workspace
import test_stage14_audit
import test_stage15_audit
import test_stage16_disorder_finite_size
import test_stage17_mu_zero_collapse
import test_stage18_disorder_universality
import test_stage19_riccati_disorder
import stage13_scattering_audit
from main_api import app
from surface_topology import analyze_surface_texture, build_icosahedral_surface


ROOT = Path(__file__).resolve().parent
CLIENT = TestClient(app)


class Stage7APITests(unittest.TestCase):
    """HTTP schema, simulation, and fail-safe API behaviour."""

    def test_health_endpoint_declares_units_and_models(self) -> None:
        response = CLIENT.get("/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["version"], "2.0.0")
        self.assertEqual(payload["units"]["hbar"], 1)
        self.assertIn("surface_texture", payload["available_models"])

    def test_periodic_chain_simulation_returns_conservation_audit(self) -> None:
        response = CLIENT.post("/simulate", json={"model": "periodic_chain", "n_sites": 12, "steps": 30})
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertTrue(payload["completed"])
        self.assertEqual(payload["steps_requested"], 30)
        self.assertIn("norm_conservation", payload["max_residuals"])
        self.assertIn("energy_conservation", payload["max_residuals"])
        self.assertEqual(payload["solver"]["factorization_count"], 1)
        json.dumps(payload, allow_nan=False)

    def test_mackay_peierls_model_keeps_3d_topology_undefined(self) -> None:
        response = CLIENT.post(
            "/simulate",
            json={"model": "mackay_peierls", "order": 2, "flux_density": 0.3, "steps": 4},
        )
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["model_metadata"]["n_sites"], 55)
        self.assertEqual(payload["topology"]["status"], "UNDEFINED")
        self.assertIn("3D", payload["topology"]["reason"])

    def test_surface_texture_api_returns_scoped_line_bundle_invariant(self) -> None:
        response = CLIENT.post(
            "/simulate",
            json={"model": "surface_texture", "order": 2, "mass_offset": 0.5, "steps": 4},
        )
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["topology"]["status"], "DEFINED")
        self.assertEqual(payload["topology"]["chern_number"], 1)
        self.assertIn("not the occupied-band Chern number", payload["topology"]["scope_warning"])

    def test_sentinel_halt_is_http_422_with_physical_reason(self) -> None:
        response = CLIENT.post(
            "/simulate",
            json={
                "model": "periodic_chain",
                "n_sites": 8,
                "steps": 3,
                "initial_state_real": [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "initial_state_imag": [0.0] * 8,
            },
        )
        self.assertEqual(response.status_code, 422)
        detail = response.json()["detail"]
        self.assertEqual(detail["code"], "norm_conservation")
        self.assertIn("norm_conservation violated", detail["reason"])
        self.assertIsNone(detail["final_state"])
        json.dumps(response.json(), allow_nan=False)

    def test_pydantic_rejects_invalid_step_count_and_extra_fields(self) -> None:
        bad_steps = CLIENT.post("/simulate", json={"steps": 0})
        self.assertEqual(bad_steps.status_code, 422)
        extra = CLIENT.post("/simulate", json={"unexpected_control": True})
        self.assertEqual(extra.status_code, 422)

    def test_texture_gap_closing_is_http_422_not_a_fake_invariant(self) -> None:
        response = CLIENT.post(
            "/simulate",
            json={"model": "surface_texture", "order": 2, "mass_offset": 1.0},
        )
        self.assertEqual(response.status_code, 422)
        detail = response.json()["detail"]
        self.assertEqual(detail["code"], "physical_model_invalid")
        self.assertIn("exchange gap closes", detail["reason"])

    def test_nonfinite_request_number_is_rejected(self) -> None:
        response = CLIENT.post(
            "/simulate",
            content=b'{"model":"periodic_chain","dt":NaN}',
            headers={"content-type": "application/json"},
        )
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("NaN", response.text)
        json.dumps(response.json(), allow_nan=False)


class Stage6T14T15Audits(unittest.TestCase):
    """Explicit tests of the surface-texture finite-size result and radial null result."""

    def test_T14_surface_line_bundle_integer_is_stable_across_three_mesh_sizes(self) -> None:
        measured: list[int] = []
        for order in (1, 2, 3):
            result = analyze_surface_texture(build_icosahedral_surface(order), 0.0, exchange=30.0, hopping=1.0)
            self.assertEqual(result["status"], "DEFINED")
            measured.append(int(result["chern_number"]))
        self.assertEqual(measured, [1, 1, 1])
        # This is the outer-surface spinor line-bundle invariant, not a full 3D occupied-band invariant.

    def test_T15_radial_localization_is_quantified_and_null_for_larger_clusters(self) -> None:
        path = ROOT / "stage6_sweep.csv"
        self.assertTrue(path.exists())
        zero_field_rows: dict[int, dict[str, Any]] = {}
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if abs(float(row["flux_density_rad_per_lattice_area"])) < 1.0e-14:
                    zero_field_rows[int(row["order"])] = row
        self.assertEqual(set(zero_field_rows), {1, 2, 3})
        for order, row in zero_field_rows.items():
            shell_weights = np.asarray(json.loads(row["shell_weights"]), dtype=np.float64)
            self.assertTrue(np.all(np.isfinite(shell_weights)))
            self.assertAlmostEqual(float(np.sum(shell_weights)), 1.0, places=12)
            self.assertGreaterEqual(float(row["radial_participation_ratio"]), 1.0)
            self.assertGreater(float(row["surface_enrichment"]), 0.0)
            self.assertEqual(row["topology_status"], "UNDEFINED_3D_GEOMETRY")
        self.assertLess(float(zero_field_rows[2]["surface_enrichment"]), 1.0)
        self.assertLess(float(zero_field_rows[3]["surface_enrichment"]), 1.0)


class Stage7FigureTests(unittest.TestCase):
    """Reproducibility and scientific-scope checks for generated figures."""

    def test_all_four_stage7_figures_exist_and_are_nonempty(self) -> None:
        expected = (
            "FIG1_architecture.png",
            "FIG2_conservation_residuals.png",
            "FIG3_surface_invariant_and_gap.png",
            "FIG4_radial_probability_localization.png",
        )
        for filename in expected:
            path = ROOT / filename
            self.assertTrue(path.exists(), filename)
            self.assertGreater(path.stat().st_size, 10_000, filename)

    def test_fig2_is_a_10000_step_audited_run(self) -> None:
        report = json.loads((ROOT / "stage7_figure_validation.json").read_text(encoding="utf-8"))
        result = report["propagation_validation"]
        self.assertTrue(result["completed"])
        self.assertEqual(result["steps"], 10_000)
        self.assertEqual(result["raw_trace_points"], 10_001)
        self.assertEqual(result["factorization_count"], 1)
        self.assertLess(result["max_norm_residual"], 1.0e-12)
        self.assertLess(result["max_norm_residual"], result["sentinel_norm_tolerance"])
        self.assertLess(result["max_energy_residual_eV"], 1.0e-10)
        self.assertGreater(abs(result["initial_energy_eV"]), 0.0)
        self.assertLess(
            result["max_relative_energy_residual"],
            result["sentinel_relative_energy_tolerance"],
        )

    def test_fig3_labels_surface_scope_and_retains_undefined_critical_points(self) -> None:
        report = json.loads((ROOT / "stage7_figure_validation.json").read_text(encoding="utf-8"))
        self.assertEqual(report["surface_phase_records"], 93)
        self.assertEqual(report["surface_phase_undefined_records"], 6)
        self.assertIn("full 3D bulk Chern remains UNDEFINED", report["surface_phase_scope"])
        with (ROOT / "FIG3_surface_sweep.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 93)
        self.assertTrue(all(row["interpretation_scope"].startswith("outer-surface") for row in rows))

    def test_fig4_reports_no_robust_surface_enrichment_for_larger_sizes(self) -> None:
        report = json.loads((ROOT / "stage7_figure_validation.json").read_text(encoding="utf-8"))
        radial = report["radial_reference"]
        by_order = {int(item["order"]): item for item in radial}
        self.assertLess(by_order[2]["surface_enrichment"], 1.0)
        self.assertLess(by_order[3]["surface_enrichment"], 1.0)
        self.assertIn("not established", report["radial_localization_interpretation"])


def tearDownModule() -> None:
    """Close the shared HTTP client so the test runner exits cleanly."""
    CLIENT.close()


def _build_unified_suite() -> unittest.TestSuite:
    """Combine every previously validated suite with Stage 7 acceptance tests."""
    suite = unittest.TestSuite()
    for module in (
        test_stage3,
        test_topology,
        test_spinful,
        test_stage6,
        test_surface_topology,
        test_hamiltonian,
        test_modeling,
        test_manybody,
        test_basis,
        test_physics,
        test_symmetry,
        test_bdg,
        test_superconducting_topology,
        test_class_d,
        test_statistics,
        test_transfer_matrix,
        test_scattering,
        test_kitaev_invariants,
        test_kitaev_invariant_grid,
        test_kitaev_riccati,
        test_kitaev_scattering,
        test_anderson_perturbation,
        test_integrations,
        test_bundle,
        test_kwant_live,
        test_real_wannier90,
        test_pythtb_live,
        test_cli,
        test_stage14_audit,
        test_stage15_audit,
        test_stage16_disorder_finite_size,
        test_stage17_mu_zero_collapse,
        test_stage18_disorder_universality,
        test_stage19_riccati_disorder,
        __import__(__name__),
    ):
        if module.__name__ == __name__:
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(Stage7APITests))
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(Stage6T14T15Audits))
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(Stage7FigureTests))
        else:
            suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(test_superatom_integration))
    for module in (
        test_scientific_artifacts,
        test_artifact_store,
        test_experiment_ingestion,
        test_project_workspace,
    ):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    from qalc_engines import superatom_dependencies_available
    if superatom_dependencies_available():
        import test_superatom_toolkit

        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(test_superatom_toolkit))
    return suite


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(_build_unified_suite())
    raise SystemExit(0 if result.wasSuccessful() else 1)
