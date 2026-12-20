"""Tests for QALC's typed, provenance-bearing scientific artifacts."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

import qalc_cli
from fastapi.testclient import TestClient
from main_api import app
from qalc_engines.artifacts import (
    ARTIFACT_SCHEMA,
    ARTIFACT_TYPES,
    ArtifactValidationError,
    artifact_sha256,
    create_artifact,
    validate_artifact,
)


SOURCE_HASH = "a" * 64


def radial_artifact():
    return create_artifact(
        artifact_id="radial-benchmark-01",
        artifact_type="superatom.radial-eigensystem",
        producer={"engine_id": "superatom-ti", "engine_version": "0.14.0"},
        scientific_context={
            "units": {"energy": "eV", "length": "nm"},
            "basis": {
                "ordering": "(a(r_1), b(r_1), a(r_2), b(r_2), ...)",
                "components": ["a", "b"],
            },
            "normalization": {"convention": "discrete_sum_dr"},
            "boundary_conditions": {"inner": "regular_at_origin", "outer": "hard_wall"},
            "conventions": {"hbar": "1"},
        },
        payload={
            "radial_grid": [0.0, 0.5, 1.0],
            "energies": [-0.1, 0.2],
            "states": [
                {"component_a": [0.1, 0.2, 0.3], "component_b": [0.3, 0.2, 0.1]},
                {"component_a": [0.2, 0.1, 0.2], "component_b": [0.1, 0.3, 0.1]},
            ],
        },
        provenance={"source_result_sha256": SOURCE_HASH},
        created_at_utc="2026-12-20T00:00:00Z",
    )


class ScientificArtifactTests(unittest.TestCase):
    def test_radial_eigensystem_round_trip_preserves_scientific_context(self):
        artifact = radial_artifact()
        normalized = validate_artifact(artifact)
        self.assertEqual(normalized["schema"], ARTIFACT_SCHEMA)
        self.assertEqual(normalized["artifact_type"], "superatom.radial-eigensystem")
        self.assertEqual(
            normalized["scientific_context"]["basis"]["ordering"],
            "(a(r_1), b(r_1), a(r_2), b(r_2), ...)",
        )
        self.assertEqual(normalized["scientific_context"]["units"]["length"], "nm")
        self.assertEqual(normalized["scientific_context"]["normalization"]["convention"], "discrete_sum_dr")
        self.assertEqual(normalized["payload"]["radial_grid"], [0.0, 0.5, 1.0])

    def test_artifact_fingerprint_is_deterministic(self):
        artifact = radial_artifact()
        reordered = copy.deepcopy(artifact)
        reordered["payload"] = dict(reversed(list(reordered["payload"].items())))
        self.assertEqual(artifact_sha256(artifact), artifact_sha256(reordered))
        self.assertEqual(len(artifact_sha256(artifact)), 64)

    def test_hermitian_complex_matrix_is_supported(self):
        artifact = create_artifact(
            artifact_id="complex-hamiltonian",
            artifact_type="qalc.hamiltonian.matrix",
            producer={"engine_id": "qalc-core", "engine_version": "2.0.0"},
            scientific_context={
                "units": {"energy": "eV"},
                "basis": {"ordering": "spin-major, site-minor"},
            },
            payload={
                "representation": "dense-row-major",
                "matrix_kind": "hamiltonian",
                "shape": [2, 2],
                "hermitian": True,
                "values": [
                    [1.0, {"real": 0.0, "imag": 1.0}],
                    [{"real": 0.0, "imag": -1.0}, 2.0],
                ],
            },
            provenance={"source_config_sha256": SOURCE_HASH},
        )
        self.assertEqual(artifact["payload"]["shape"], [2, 2])

    def test_non_hermitian_matrix_is_rejected_when_marked_hermitian(self):
        bad = {
            "schema": ARTIFACT_SCHEMA,
            "schema_version": 1,
            "artifact_id": "bad-h",
            "artifact_type": "qalc.hamiltonian.matrix",
            "created_at_utc": "2026-12-20T00:00:00Z",
            "producer": {"engine_id": "qalc-core"},
            "scientific_context": {
                "units": {"energy": "eV"},
                "basis": {"ordering": "site-major"},
            },
            "payload": {
                "representation": "dense-row-major",
                "matrix_kind": "hamiltonian",
                "shape": [2, 2],
                "hermitian": True,
                "values": [[1.0, 2.0], [3.0, 4.0]],
            },
            "provenance": {"source_result_sha256": SOURCE_HASH},
        }
        with self.assertRaisesRegex(ArtifactValidationError, "not Hermitian"):
            validate_artifact(bad)

    def test_matrix_shape_must_match_values(self):
        bad = {
            "schema": ARTIFACT_SCHEMA,
            "schema_version": 1,
            "artifact_id": "bad-shape",
            "artifact_type": "qalc.hamiltonian.matrix",
            "created_at_utc": "2026-12-20T00:00:00Z",
            "producer": {"engine_id": "qalc-core"},
            "scientific_context": {"units": {"energy": "eV"}, "basis": {"ordering": "site-major"}},
            "payload": {
                "representation": "dense-row-major",
                "matrix_kind": "hamiltonian",
                "shape": [3, 3],
                "hermitian": False,
                "values": [[1.0, 0.0], [0.0, 1.0]],
            },
            "provenance": {"source_result_sha256": SOURCE_HASH},
        }
        with self.assertRaisesRegex(ArtifactValidationError, "row count"):
            validate_artifact(bad)

    def test_radial_artifact_requires_units_basis_normalization_and_boundary(self):
        bad = radial_artifact()
        del bad["scientific_context"]["boundary_conditions"]
        with self.assertRaisesRegex(ArtifactValidationError, "boundary_conditions"):
            validate_artifact(bad)

    def test_radial_grid_must_be_strictly_increasing_and_match_state_vectors(self):
        bad = radial_artifact()
        bad["payload"]["radial_grid"] = [0.0, 1.0, 0.5]
        with self.assertRaisesRegex(ArtifactValidationError, "strictly increasing"):
            validate_artifact(bad)
        bad = radial_artifact()
        bad["payload"]["states"][0]["component_a"] = [0.1, 0.2]
        with self.assertRaisesRegex(ArtifactValidationError, "length does not match"):
            validate_artifact(bad)

    def test_discrete_eigensystem_checks_state_count_and_dimensions(self):
        artifact = create_artifact(
            artifact_id="two-state-system",
            artifact_type="qalc.eigensystem",
            producer={"engine_id": "qalc-core"},
            scientific_context={
                "units": {"energy": "eV"},
                "basis": {"ordering": "site-major"},
                "normalization": {"convention": "euclidean_l2"},
            },
            payload={"eigenvalues": [-1.0, 1.0], "eigenvectors": [[1.0, 0.0], [0.0, 1.0]]},
            provenance={"source_result_sha256": SOURCE_HASH},
        )
        self.assertEqual(len(artifact["payload"]["eigenvalues"]), 2)
        broken = copy.deepcopy(artifact)
        broken["payload"]["eigenvectors"][1] = [1.0]
        with self.assertRaisesRegex(ArtifactValidationError, "same basis dimension"):
            validate_artifact(broken)

    def test_spectrum_and_observable_series_require_explicit_units(self):
        spectrum = create_artifact(
            artifact_id="energy-window",
            artifact_type="qalc.spectrum",
            producer={"engine_id": "qalc-core"},
            scientific_context={"units": {"energy": "eV"}},
            payload={"energy_values": [-0.2, 0.0, 0.2]},
            provenance={"source_result_sha256": SOURCE_HASH},
        )
        self.assertEqual(spectrum["payload"]["energy_values"], [-0.2, 0.0, 0.2])

        observable = create_artifact(
            artifact_id="density-profile",
            artifact_type="qalc.observable-series",
            producer={"engine_id": "qalc-core"},
            scientific_context={"units": {"x": "nm", "y": "nm^-1"}},
            payload={
                "quantity": "radial probability density",
                "x_values": [0.0, 0.5, 1.0],
                "y_values": [0.1, 0.2, 0.1],
            },
            provenance={"source_result_sha256": SOURCE_HASH},
        )
        self.assertEqual(len(observable["payload"]["x_values"]), 3)

    def test_type_specific_payloads_reject_unknown_fields(self):
        bad = radial_artifact()
        bad["payload"]["guess_the_units"] = "eV"
        with self.assertRaisesRegex(ArtifactValidationError, "unsupported fields"):
            validate_artifact(bad)

    def test_validation_report_is_explicit_about_indeterminate_checks(self):
        artifact = create_artifact(
            artifact_id="convergence-audit",
            artifact_type="qalc.validation-report",
            producer={"engine_id": "qalc-core"},
            scientific_context={"validation": {"scope": "grid convergence"}},
            payload={
                "status": "indeterminate",
                "checks": [
                    {"name": "grid-refinement", "status": "indeterminate"},
                    {"name": "reference-comparison", "status": "not_run"},
                ],
            },
            provenance={"parent_artifact_ids": ["radial-benchmark-01"]},
        )
        self.assertEqual(artifact["payload"]["status"], "indeterminate")

    def test_unknown_types_invalid_hashes_and_non_json_numbers_are_rejected(self):
        bad = radial_artifact()
        bad["artifact_type"] = "qalc.magic-output"
        with self.assertRaisesRegex(ArtifactValidationError, "unsupported artifact_type"):
            validate_artifact(bad)
        bad = radial_artifact()
        bad["provenance"]["source_result_sha256"] = "not-a-hash"
        with self.assertRaisesRegex(ArtifactValidationError, "SHA-256"):
            validate_artifact(bad)
        bad = radial_artifact()
        bad["payload"]["energies"][0] = float("nan")
        with self.assertRaises(ArtifactValidationError):
            validate_artifact(bad)

    def test_artifacts_reject_non_json_python_values_and_non_utc_timestamps(self):
        bad = radial_artifact()
        bad["scientific_context"]["conventions"] = {"not_json": (1, 2)}
        with self.assertRaisesRegex(ArtifactValidationError, "non-JSON value"):
            validate_artifact(bad)

        bad = radial_artifact()
        bad["created_at_utc"] = "2026-12-20T06:00:00+06:00"
        with self.assertRaisesRegex(ArtifactValidationError, "UTC timezone"):
            validate_artifact(bad)

    def test_cli_artifact_validation_reports_a_fingerprint(self):
        artifact = radial_artifact()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "artifact.json"
            normalized_path = root / "normalized.json"
            input_path.write_text(json.dumps(artifact), encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = qalc_cli.main([
                    "artifact", "validate",
                    "--input", str(input_path),
                    "--normalized-output", str(normalized_path),
                ])
            self.assertEqual(code, 0)
            report = json.loads(output.getvalue())
            self.assertEqual(report["status"], "valid")
            self.assertEqual(report["artifact_id"], "radial-benchmark-01")
            self.assertEqual(len(report["artifact_sha256"]), 64)
            self.assertEqual(
                json.loads(normalized_path.read_text(encoding="utf-8"))["artifact_type"],
                "superatom.radial-eigensystem",
            )

    def test_local_api_validates_artifacts_and_returns_structured_errors(self):
        with TestClient(app) as client:
            response = client.post("/artifacts/validate", json=radial_artifact())
            self.assertEqual(response.status_code, 200, response.text)
            report = response.json()
            self.assertEqual(report["status"], "valid")
            self.assertEqual(report["artifact_id"], "radial-benchmark-01")
            self.assertEqual(len(report["artifact_sha256"]), 64)

            invalid = radial_artifact()
            invalid["scientific_context"].pop("units")
            response = client.post("/artifacts/validate", json=invalid)
            self.assertEqual(response.status_code, 422)
            self.assertEqual(
                response.json()["detail"]["code"], "artifact_validation_failed"
            )

    def test_supported_type_registry_is_explicit(self):
        self.assertEqual(len(ARTIFACT_TYPES), 6)
        self.assertIn("qalc.hamiltonian.matrix", ARTIFACT_TYPES)
        self.assertIn("superatom.radial-eigensystem", ARTIFACT_TYPES)


if __name__ == "__main__":
    unittest.main()
