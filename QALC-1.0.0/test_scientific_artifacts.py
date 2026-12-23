"""Tests for QALC's typed, provenance-bearing scientific artifacts."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import qalc_cli
from fastapi.testclient import TestClient
from main_api import app
from qalc_engines import run_engine, superatom_dependencies_available
from qalc_engines.artifacts import (
    ARTIFACT_SCHEMA,
    ARTIFACT_TYPES,
    ArtifactValidationError,
    artifact_sha256,
    create_artifact,
    extract_superatom_radial_eigensystem,
    extract_furqan_pde_run_diagnostics,
    extract_qalc_core_validation_report,
    extract_qalc_core_wavefunction_state,
    extract_qalc_core_hamiltonian_matrix,
    diagonalize_hermitian_hamiltonian_artifact,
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
                "normalization": {"convention": "orthonormal_site_basis"},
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
                "normalization": {"convention": "orthonormal_site_basis"},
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
            "scientific_context": {
                "units": {"energy": "eV"},
                "basis": {"ordering": "site-major"},
                "normalization": {"convention": "orthonormal_site_basis"},
            },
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

    def test_validation_report_summary_cannot_overstate_failed_or_unrun_checks(self):
        report = create_artifact(
            artifact_id="false-pass-report",
            artifact_type="qalc.validation-report",
            producer={"engine_id": "qalc-core"},
            scientific_context={"validation": {"scope": "numerical residual"}},
            payload={
                "status": "failed",
                "checks": [{"name": "residual", "status": "failed"}],
            },
            provenance={"parent_artifact_ids": ["radial-benchmark-01"]},
        )
        report["payload"]["status"] = "passed"
        with self.assertRaisesRegex(ArtifactValidationError, "conflicts with check outcomes"):
            validate_artifact(report)

        report = create_artifact(
            artifact_id="unrun-pass-report",
            artifact_type="qalc.validation-report",
            producer={"engine_id": "qalc-core"},
            scientific_context={"validation": {"scope": "numerical residual"}},
            payload={
                "status": "indeterminate",
                "checks": [{"name": "residual", "status": "not_run"}],
            },
            provenance={"parent_artifact_ids": ["radial-benchmark-01"]},
        )
        report["payload"]["status"] = "passed"
        with self.assertRaisesRegex(ArtifactValidationError, "conflicts with check outcomes"):
            validate_artifact(report)

    def test_artifact_with_non_string_mapping_key_fails_as_validation_error(self):
        artifact = radial_artifact()
        artifact["payload"][1] = "invalid key"
        with self.assertRaisesRegex(ArtifactValidationError, "keys must be strings"):
            validate_artifact(artifact)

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

        bad = radial_artifact()
        bad["payload"]["energies"][0] = 10**400
        with self.assertRaisesRegex(ArtifactValidationError, "finite JSON number"):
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

    def _synthetic_qalc_core_engine_result(self):
        input_configuration = {
            "model": "periodic_chain",
            "n_sites": 8,
            "steps": 3,
            "dt": 0.02,
            "norm_tolerance": 1e-10,
            "relative_energy_tolerance": 1e-8,
        }
        canonical_input = json.dumps(
            input_configuration, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        config_sha256 = hashlib.sha256(canonical_input.encode("utf-8")).hexdigest()
        return {
            "schema": "qalc.engine-run-result",
            "schema_version": 1,
            "engine": {"id": "qalc-core", "name": "QALC Core", "version": "2.0.0"},
            "native_result": {
                "schema": "qalc-core.simulation-result",
                "schema_version": 1,
                "report": {
                    "completed": True,
                    "steps_requested": 3,
                    "dt": 0.02,
                    "total_time": 0.06,
                    "max_residuals": {"norm": 1e-14, "energy": 1e-15},
                },
            },
            "provenance": {
                "configuration_sha256": config_sha256,
                "executed_at_utc": "2026-12-20T00:00:00+00:00",
                "input_configuration": input_configuration,
            },
        }

    def _synthetic_superatom_engine_result(self):
        input_configuration = {
            "schema_version": 1,
            "study": {"title": "Synthetic extraction fixture"},
            "calculations": [{
                "id": "radial-states",
                "operation": "fd_eigensystem",
                "parameters": {"j": 0.5, "parity": 1, "radius": 1.5},
            }],
        }
        canonical_input = json.dumps(
            input_configuration, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        config_sha256 = hashlib.sha256(canonical_input.encode("utf-8")).hexdigest()
        return {
            "schema": "qalc.engine-run-result",
            "schema_version": 1,
            "engine": {
                "id": "superatom-ti",
                "name": "Superatom TI Toolkit",
                "version": "0.14.0",
            },
            "provenance": {"configuration_sha256": config_sha256},
            "native_result": {
                "schema": "superatom.run-results",
                "schema_version": 1,
                "report": {
                    "software": {"version": "0.14.0"},
                    "provenance": {
                        "config_sha256": config_sha256,
                        "input_configuration": input_configuration,
                        "executed_at_utc": "2026-12-20T00:00:00+00:00",
                    },
                    "calculations": [{
                        "id": "radial-states",
                        "operation": "fd_eigensystem",
                        "execution_status": "completed",
                        "model": {
                            "parameters": {"A": 1.0, "B": 1.0, "M": 4.75},
                            "units": {"energy": "eV", "length": "nm"},
                        },
                        "result": {
                            "method": "independent_radial_finite_difference_eigensystem",
                            "status": "states_found",
                            "radius": 1.5,
                            "energy_window": [-0.3, 0.3],
                            "sector": {"j": 0.5, "parity": 1},
                            "grid": {
                                "interior_points": 3,
                                "spacing": 0.375,
                                "radius_unit": "same unit as the radius input",
                                "boundary_condition": "Dirichlet hard wall",
                            },
                            "basis": {
                                "ordering": "(a(r_1), b(r_1), a(r_2), b(r_2), ...)",
                                "radial_grid": "interior points r_i=i*h, i=1,...,n",
                                "normalization": "h*sum_i(|a_i|^2+|b_i|^2)=1",
                                "component_units": "length^(-1/2) when radius is expressed in a length unit",
                                "global_sign": "largest-magnitude component is non-negative",
                                "degeneracy_note": "compare a degenerate subspace or projector",
                            },
                            "radial_grid": [0.375, 0.75, 1.125],
                            "energies": [-0.1],
                            "states": [{
                                "spectral_index": 0,
                                "energy": -0.1,
                                "component_a": [0.1, 0.2, 0.3],
                                "component_b": [0.3, 0.2, 0.1],
                                "discrete_radial_norm": 1.0,
                            }],
                            "warning": "Finite-difference states require a grid convergence study.",
                        },
                    }],
                },
            },
        }

    def test_qalc_core_extractor_records_execution_and_sentinel_scope_only(self):
        engine_result = self._synthetic_qalc_core_engine_result()
        artifact = extract_qalc_core_validation_report(engine_result)
        self.assertEqual(artifact["artifact_type"], "qalc.validation-report")
        self.assertEqual(artifact["payload"]["status"], "passed")
        self.assertEqual(len(artifact["payload"]["checks"]), 3)
        self.assertIn(
            "not physical",
            artifact["provenance"]["notes"],
        )
        self.assertEqual(
            artifact["scientific_context"]["validation"]["maximum_symbolic_residuals"],
            {"norm": 1e-14, "energy": 1e-15},
        )
        self.assertEqual(
            len(artifact["provenance"]["source_result_sha256"]), 64
        )

    def test_qalc_core_extractor_rejects_halted_or_tampered_results(self):
        engine_result = self._synthetic_qalc_core_engine_result()
        engine_result["native_result"]["report"]["completed"] = False
        with self.assertRaisesRegex(ArtifactValidationError, "completed simulation"):
            extract_qalc_core_validation_report(engine_result)

        engine_result = self._synthetic_qalc_core_engine_result()
        engine_result["provenance"]["input_configuration"]["steps"] = 100
        with self.assertRaisesRegex(ArtifactValidationError, "does not match its preserved input"):
            extract_qalc_core_validation_report(engine_result)

    def test_qalc_core_extractor_accepts_real_engine_output(self):
        engine_result = run_engine(
            "qalc-core",
            {"model": "periodic_chain", "n_sites": 8, "steps": 3, "dt": 0.02},
        )
        artifact = extract_qalc_core_validation_report(engine_result)
        self.assertEqual(artifact["artifact_type"], "qalc.validation-report")
        self.assertEqual(artifact["payload"]["status"], "passed")
        self.assertEqual(
            artifact["provenance"]["source_config_sha256"],
            engine_result["provenance"]["configuration_sha256"],
        )

    def test_explicit_extractor_preserves_superatom_radial_semantics_and_provenance(self):
        engine_result = self._synthetic_superatom_engine_result()
        source_snapshot = copy.deepcopy(engine_result)
        artifact = extract_superatom_radial_eigensystem(engine_result, "radial-states")

        self.assertEqual(artifact["artifact_type"], "superatom.radial-eigensystem")
        self.assertEqual(artifact["producer"]["engine_id"], "superatom-ti")
        self.assertEqual(
            artifact["scientific_context"]["basis"]["ordering"],
            "(a(r_1), b(r_1), a(r_2), b(r_2), ...)",
        )
        self.assertEqual(
            artifact["scientific_context"]["normalization"]["convention"],
            "h*sum_i(|a_i|^2+|b_i|^2)=1",
        )
        self.assertEqual(
            artifact["scientific_context"]["boundary_conditions"]["outer"],
            "Dirichlet hard wall",
        )
        self.assertEqual(
            artifact["provenance"]["source_config_sha256"],
            engine_result["native_result"]["report"]["provenance"]["config_sha256"],
        )
        self.assertEqual(len(artifact["provenance"]["source_result_sha256"]), 64)
        self.assertEqual(engine_result, source_snapshot)
        self.assertEqual(
            artifact["payload"]["states"],
            engine_result["native_result"]["report"]["calculations"][0]["result"]["states"],
        )
        self.assertEqual(
            artifact["artifact_id"],
            extract_superatom_radial_eigensystem(engine_result, "radial-states")["artifact_id"],
        )

    def test_explicit_extractor_rejects_tampered_source_provenance(self):
        engine_result = self._synthetic_superatom_engine_result()
        engine_result["provenance"]["configuration_sha256"] = "b" * 64
        with self.assertRaisesRegex(ArtifactValidationError, "does not match the native report"):
            extract_superatom_radial_eigensystem(engine_result, "radial-states")

        engine_result = self._synthetic_superatom_engine_result()
        engine_result["native_result"]["report"]["provenance"]["input_configuration"]["study"]["title"] = "Tampered"
        with self.assertRaisesRegex(ArtifactValidationError, "does not match its preserved input"):
            extract_superatom_radial_eigensystem(engine_result, "radial-states")

        engine_result = self._synthetic_superatom_engine_result()
        engine_result["native_result"]["report"]["software"]["version"] = "0.13.0"
        with self.assertRaisesRegex(ArtifactValidationError, "version does not match"):
            extract_superatom_radial_eigensystem(engine_result, "radial-states")

    @unittest.skipUnless(
        superatom_dependencies_available(),
        "install qalc[superatom] to test extraction from a real Superatom execution",
    )
    def test_extractor_accepts_real_superatom_fd_eigensystem_output(self):
        config = {
            "schema_version": 1,
            "study": {"title": "Artifact extraction regression"},
            "model": {
                "A": 1.0, "B": 1.0, "M": 4.75,
                "units": {"energy": "eV", "length": "nm", "convention": "hbar=1"},
            },
            "calculations": [{
                "id": "radial-real-run",
                "operation": "fd_eigensystem",
                "parameters": {
                    "j": 0.5, "parity": 1, "radius": 1.5968885466001494,
                    "energy_min": -0.3, "energy_max": 0.3,
                    "n": 80, "max_states": 8,
                },
            }],
        }
        engine_result = run_engine("superatom-ti", config)
        artifact = extract_superatom_radial_eigensystem(
            engine_result, "radial-real-run"
        )
        self.assertEqual(artifact["artifact_type"], "superatom.radial-eigensystem")
        self.assertGreater(len(artifact["payload"]["states"]), 0)
        self.assertEqual(len(artifact["payload"]["radial_grid"]), 80)
        self.assertEqual(
            artifact["scientific_context"]["boundary_conditions"]["outer"],
            "Dirichlet hard wall",
        )
        self.assertEqual(
            artifact["provenance"]["source_config_sha256"],
            engine_result["native_result"]["report"]["provenance"]["config_sha256"],
        )

    def test_explicit_extractor_rejects_incompatible_or_incomplete_engine_results(self):
        engine_result = self._synthetic_superatom_engine_result()
        engine_result["engine"]["id"] = "qalc-core"
        with self.assertRaisesRegex(ArtifactValidationError, "superatom-ti"):
            extract_superatom_radial_eigensystem(engine_result, "radial-states")

        engine_result = self._synthetic_superatom_engine_result()
        engine_result["native_result"]["report"]["calculations"][0]["operation"] = "spectrum"
        with self.assertRaisesRegex(ArtifactValidationError, "not an fd_eigensystem"):
            extract_superatom_radial_eigensystem(engine_result, "radial-states")

        engine_result = self._synthetic_superatom_engine_result()
        engine_result["native_result"]["report"]["calculations"][0]["result"]["status"] = "no_states_in_window"
        engine_result["native_result"]["report"]["calculations"][0]["result"]["states"] = []
        with self.assertRaisesRegex(ArtifactValidationError, "contains no states"):
            extract_superatom_radial_eigensystem(engine_result, "radial-states")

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

    def test_cli_extracts_qalc_core_validation_artifact(self):
        engine_result = self._synthetic_qalc_core_engine_result()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "core-engine-result.json"
            output_path = root / "validation-artifact.json"
            input_path.write_text(json.dumps(engine_result), encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = qalc_cli.main([
                    "artifact", "extract-qalc-core-validation",
                    "--input", str(input_path),
                    "--output", str(output_path),
                ])
            self.assertEqual(code, 0)
            report = json.loads(output.getvalue())
            self.assertEqual(report["status"], "extracted")
            self.assertEqual(report["artifact_type"], "qalc.validation-report")
            written = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(written["payload"]["status"], "passed")
            self.assertEqual(len(report["artifact_sha256"]), 64)

    def test_local_api_extracts_qalc_core_validation_artifact(self):
        engine_result = self._synthetic_qalc_core_engine_result()
        with TestClient(app) as client:
            response = client.post(
                "/artifacts/extract/qalc-core-validation",
                json=engine_result,
            )
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertEqual(body["artifact"]["artifact_type"], "qalc.validation-report")
            self.assertEqual(body["artifact"]["payload"]["status"], "passed")
            self.assertEqual(len(body["artifact_sha256"]), 64)

    def test_qalc_core_extraction_and_diagonalization_api_end_to_end(self):
        engine_result = run_engine(
            "qalc-core",
            {"model": "periodic_chain", "n_sites": 8, "steps": 3, "dt": 0.02},
        )
        with TestClient(app) as client:
            wave = client.post(
                "/artifacts/extract/qalc-core-wavefunction-state",
                json=engine_result,
            )
            self.assertEqual(wave.status_code, 200, wave.text)
            self.assertEqual(wave.json()["artifact"]["artifact_type"], "qalc.wavefunction-state")

            hamiltonian = client.post(
                "/artifacts/extract/qalc-core-hamiltonian",
                json=engine_result,
            )
            self.assertEqual(hamiltonian.status_code, 200, hamiltonian.text)
            matrix_artifact = hamiltonian.json()["artifact"]
            self.assertEqual(matrix_artifact["artifact_type"], "qalc.hamiltonian.matrix")

            diagonalized = client.post(
                "/artifacts/analyze/diagonalize",
                json={"hamiltonian_artifact": matrix_artifact},
            )
            self.assertEqual(diagonalized.status_code, 200, diagonalized.text)
            self.assertEqual(
                diagonalized.json()["spectrum"]["artifact_type"],
                "qalc.spectrum",
            )
            self.assertEqual(
                diagonalized.json()["eigensystem"]["artifact_type"],
                "qalc.eigensystem",
            )
            self.assertEqual(len(diagonalized.json()["spectrum_sha256"]), 64)

    def test_qalc_core_extractor_cli_commands_and_diagonalize(self):
        engine_result = run_engine(
            "qalc-core",
            {"model": "periodic_chain", "n_sites": 8, "steps": 3, "dt": 0.02},
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_path = root / "core-run.json"
            wave_path = root / "wavefunction.json"
            matrix_path = root / "hamiltonian.json"
            spectrum_path = root / "spectrum.json"
            eigen_path = root / "eigensystem.json"
            run_path.write_text(json.dumps(engine_result), encoding="utf-8")

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = qalc_cli.main([
                    "artifact", "extract-qalc-core-wavefunction",
                    "--input", str(run_path), "--output", str(wave_path),
                ])
            self.assertEqual(code, 0)
            self.assertEqual(
                json.loads(wave_path.read_text(encoding="utf-8"))["artifact_type"],
                "qalc.wavefunction-state",
            )

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = qalc_cli.main([
                    "artifact", "extract-qalc-core-hamiltonian",
                    "--input", str(run_path), "--output", str(matrix_path),
                ])
            self.assertEqual(code, 0)
            self.assertEqual(
                json.loads(matrix_path.read_text(encoding="utf-8"))["artifact_type"],
                "qalc.hamiltonian.matrix",
            )

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = qalc_cli.main([
                    "artifact", "diagonalize",
                    "--input", str(matrix_path),
                    "--spectrum-output", str(spectrum_path),
                    "--eigensystem-output", str(eigen_path),
                ])
            self.assertEqual(code, 0)
            self.assertEqual(
                json.loads(spectrum_path.read_text(encoding="utf-8"))["artifact_type"],
                "qalc.spectrum",
            )
            self.assertEqual(
                json.loads(eigen_path.read_text(encoding="utf-8"))["artifact_type"],
                "qalc.eigensystem",
            )

    def test_cli_extracts_superatom_radial_artifact(self):
        engine_result = self._synthetic_superatom_engine_result()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "engine-result.json"
            output_path = root / "radial-artifact.json"
            input_path.write_text(json.dumps(engine_result), encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = qalc_cli.main([
                    "artifact", "extract-superatom-radial",
                    "--input", str(input_path),
                    "--calculation-id", "radial-states",
                    "--output", str(output_path),
                ])
            self.assertEqual(code, 0)
            report = json.loads(output.getvalue())
            self.assertEqual(report["status"], "extracted")
            self.assertEqual(report["artifact_type"], "superatom.radial-eigensystem")
            self.assertEqual(len(report["artifact_sha256"]), 64)
            written = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(written["artifact_id"], report["artifact_id"])

    def test_local_api_extracts_radial_artifact_and_rejects_unknown_fields(self):
        engine_result = self._synthetic_superatom_engine_result()
        with TestClient(app) as client:
            response = client.post(
                "/artifacts/extract/superatom-radial-eigensystem",
                json={
                    "engine_run_result": engine_result,
                    "calculation_id": "radial-states",
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertEqual(
                body["artifact"]["artifact_type"], "superatom.radial-eigensystem"
            )
            self.assertEqual(len(body["artifact_sha256"]), 64)

            response = client.post(
                "/artifacts/extract/superatom-radial-eigensystem",
                json={
                    "engine_run_result": engine_result,
                    "calculation_id": "radial-states",
                    "unexpected": True,
                },
            )
            self.assertEqual(response.status_code, 422)
            self.assertEqual(
                response.json()["detail"]["code"], "artifact_extraction_failed"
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

    def test_qalc_core_extracts_periodic_chain_wavefunction_state(self):
        engine_result = run_engine(
            "qalc-core",
            {"model": "periodic_chain", "n_sites": 8, "steps": 5, "dt": 0.02},
        )
        artifact = extract_qalc_core_wavefunction_state(engine_result)
        self.assertEqual(artifact["artifact_type"], "qalc.wavefunction-state")
        self.assertEqual(artifact["scientific_context"]["basis"]["dimension"], 8)
        self.assertEqual(artifact["scientific_context"]["boundary_conditions"]["spatial"], "periodic ring")
        self.assertEqual(len(artifact["payload"]["amplitudes"]), 8)
        self.assertAlmostEqual(artifact["payload"]["norm"], 1.0, places=10)
        self.assertEqual(len(artifact["provenance"]["source_result_sha256"]), 64)

    def test_wavefunction_artifact_checks_norm_consistency_and_basis_dimension(self):
        engine_result = run_engine(
            "qalc-core",
            {"model": "periodic_chain", "n_sites": 8, "steps": 2, "dt": 0.02},
        )
        artifact = extract_qalc_core_wavefunction_state(engine_result)
        bad = copy.deepcopy(artifact)
        bad["payload"]["norm"] = 0.5
        with self.assertRaisesRegex(ArtifactValidationError, "does not match"):
            validate_artifact(bad)
        bad = copy.deepcopy(artifact)
        bad["scientific_context"]["basis"]["dimension"] = 9
        with self.assertRaisesRegex(ArtifactValidationError, "does not match basis dimension"):
            validate_artifact(bad)

    def test_diagonalization_rejects_state_normalization_as_basis_orthonormality(self):
        ambiguous = create_artifact(
            artifact_id="ambiguous-normalization-h",
            artifact_type="qalc.hamiltonian.matrix",
            producer={"engine_id": "qalc-core"},
            scientific_context={
                "units": {"energy": "eV"},
                "basis": {"ordering": "site-major"},
                "normalization": {"convention": "euclidean_l2"},
            },
            payload={
                "representation": "dense-row-major",
                "matrix_kind": "hamiltonian",
                "shape": [2, 2],
                "hermitian": True,
                "values": [[1.0, 0.0], [0.0, 2.0]],
            },
            provenance={"source_result_sha256": SOURCE_HASH},
        )
        with self.assertRaisesRegex(ArtifactValidationError, "orthonormal basis"):
            diagonalize_hermitian_hamiltonian_artifact(ambiguous)

    def test_hamiltonian_artifact_requires_explicit_basis_normalization(self):
        bad = {
            "schema": ARTIFACT_SCHEMA,
            "schema_version": 1,
            "artifact_id": "missing-basis-normalization",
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
                "values": [[1.0, 0.0], [0.0, 1.0]],
            },
            "provenance": {"source_result_sha256": SOURCE_HASH},
        }
        with self.assertRaisesRegex(ArtifactValidationError, "normalization"):
            validate_artifact(bad)

    def test_qalc_core_wavefunction_extractor_rejects_unsupported_basis_and_tampered_input(self):
        unsupported = run_engine(
            "qalc-core",
            {"model": "mackay_peierls", "order": 1, "steps": 2, "dt": 0.02},
        )
        with self.assertRaisesRegex(ArtifactValidationError, "only the periodic_chain"):
            extract_qalc_core_wavefunction_state(unsupported)

        periodic = run_engine(
            "qalc-core",
            {"model": "periodic_chain", "n_sites": 8, "steps": 2, "dt": 0.02},
        )
        periodic["provenance"]["input_configuration"]["n_sites"] = 9
        with self.assertRaisesRegex(ArtifactValidationError, "fingerprint"):
            extract_qalc_core_wavefunction_state(periodic)

    def test_qalc_core_periodic_chain_hamiltonian_reconstruction_and_diagonalization(self):
        from solvers import periodic_chain_reference_spectrum

        configuration = {
            "model": "periodic_chain",
            "n_sites": 8,
            "hopping_eV": 0.35,
            "onsite_eV": -0.12,
            "lattice_spacing": 1.5,
            "steps": 3,
            "dt": 0.02,
        }
        engine_result = run_engine("qalc-core", configuration)
        matrix_artifact = extract_qalc_core_hamiltonian_matrix(engine_result)
        self.assertEqual(matrix_artifact["artifact_type"], "qalc.hamiltonian.matrix")
        self.assertEqual(matrix_artifact["payload"]["shape"], [8, 8])
        self.assertTrue(matrix_artifact["payload"]["hermitian"])
        self.assertEqual(
            matrix_artifact["scientific_context"]["basis"]["ordering"],
            "one orbital per site; ascending periodic-chain site index 0..N-1",
        )

        spectrum, eigensystem = diagonalize_hermitian_hamiltonian_artifact(
            matrix_artifact, tolerance=1e-10
        )
        expected = periodic_chain_reference_spectrum(
            n_sites=8,
            hopping=0.35,
            lattice_spacing=1.5,
            onsite=-0.12,
        )
        self.assertEqual(spectrum["artifact_type"], "qalc.spectrum")
        self.assertEqual(eigensystem["artifact_type"], "qalc.eigensystem")
        self.assertEqual(len(spectrum["payload"]["energy_values"]), 8)
        self.assertEqual(len(eigensystem["payload"]["eigenvectors"]), 8)
        for actual, reference in zip(spectrum["payload"]["energy_values"], expected):
            self.assertAlmostEqual(actual, float(reference), places=10)
        self.assertEqual(
            eigensystem["provenance"]["parent_artifact_ids"],
            [matrix_artifact["artifact_id"]],
        )
        self.assertLess(
            eigensystem["scientific_context"]["validation"]["eigenpair_relative_frobenius_residual"],
            1e-10,
        )

    def test_qalc_core_hamiltonian_reconstruction_cross_checks_report_metadata_and_state(self):
        configuration = {
            "model": "periodic_chain",
            "n_sites": 8,
            "hopping_eV": 0.25,
            "onsite_eV": -0.05,
            "lattice_spacing": 1.25,
            "steps": 3,
            "dt": 0.02,
        }
        engine_result = run_engine("qalc-core", configuration)
        bad_metadata = copy.deepcopy(engine_result)
        bad_metadata["native_result"]["report"]["model_metadata"]["hopping_eV"] = 0.5
        with self.assertRaisesRegex(ArtifactValidationError, "does not match the preserved input"):
            extract_qalc_core_hamiltonian_matrix(bad_metadata)

        bad_state = copy.deepcopy(engine_result)
        bad_state["native_result"]["report"]["final_state"]["energy"] += 0.1
        with self.assertRaisesRegex(ArtifactValidationError, "does not match the reconstructed Hamiltonian"):
            extract_qalc_core_hamiltonian_matrix(bad_state)

    def test_diagonalization_rejects_overlap_and_non_hermitian_inputs(self):
        overlap = create_artifact(
            artifact_id="overlap-not-hamiltonian",
            artifact_type="qalc.hamiltonian.matrix",
            producer={"engine_id": "qalc-core"},
            scientific_context={
                "units": {"matrix": "dimensionless"},
                "basis": {"ordering": "site-major"},
            },
            payload={
                "representation": "dense-row-major",
                "matrix_kind": "overlap",
                "shape": [2, 2],
                "hermitian": True,
                "values": [[1.0, 0.0], [0.0, 1.0]],
            },
            provenance={"source_result_sha256": SOURCE_HASH},
        )
        with self.assertRaisesRegex(ArtifactValidationError, "Hamiltonian matrix"):
            diagonalize_hermitian_hamiltonian_artifact(overlap)

        non_hermitian = {
            "schema": ARTIFACT_SCHEMA,
            "schema_version": 1,
            "artifact_id": "non-hermitian-h",
            "artifact_type": "qalc.hamiltonian.matrix",
            "created_at_utc": "2026-12-20T00:00:00Z",
            "producer": {"engine_id": "qalc-core"},
            "scientific_context": {
                "units": {"energy": "eV"},
                "basis": {"ordering": "site-major"},
                "normalization": {"convention": "orthonormal_site_basis"},
            },
            "payload": {
                "representation": "dense-row-major",
                "matrix_kind": "hamiltonian",
                "shape": [2, 2],
                "hermitian": False,
                "values": [[1.0, 2.0], [0.0, 1.0]],
            },
            "provenance": {"source_result_sha256": SOURCE_HASH},
        }
        with self.assertRaisesRegex(ArtifactValidationError, "explicitly Hermitian"):
            diagonalize_hermitian_hamiltonian_artifact(non_hermitian)

    def test_furqan_pde_diagnostics_extractor_preserves_hashes_and_native_summary(self):
        configuration = {
            "solver_name": "reaction_diffusion",
            "params": {"nx": 16, "ny": 16},
            "total_time": 0.001,
            "target_dt": 0.0001,
            "max_steps": 100,
        }
        result = run_engine("furqan", configuration)
        self.assertEqual(result["execution_status"], "succeeded")
        artifact = extract_furqan_pde_run_diagnostics(result)
        self.assertEqual(artifact["artifact_type"], "furqan.pde-run-diagnostics")
        self.assertEqual(artifact["producer"]["engine_id"], "furqan")
        self.assertEqual(
            artifact["payload"]["final_state_summary"],
            result["native_result"]["report"]["final_state_summary"],
        )
        self.assertEqual(
            artifact["payload"]["stability_log"],
            result["native_result"]["report"]["stability_log"],
        )
        self.assertEqual(
            artifact["provenance"]["source_config_sha256"],
            result["provenance"]["configuration_sha256"],
        )
        self.assertEqual(
            artifact["provenance"]["source_result_sha256"],
            hashlib.sha256(
                json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest(),
        )
        self.assertFalse(
            artifact["scientific_context"]["validation"][
                "numerical_results_automatically_certified"
            ]
        )
        self.assertEqual(validate_artifact(artifact), artifact)

        tampered = copy.deepcopy(result)
        tampered["provenance"]["input_configuration"]["params"]["nx"] = 32
        with self.assertRaisesRegex(ArtifactValidationError, "fingerprint"):
            extract_furqan_pde_run_diagnostics(tampered)

    def test_furqan_diagnostics_artifact_rejects_inconsistent_execution_and_logs(self):
        configuration = {
            "solver_name": "reaction_diffusion",
            "params": {"nx": 16, "ny": 16},
            "total_time": 0.001,
            "target_dt": 0.0001,
            "max_steps": 100,
        }
        artifact = extract_furqan_pde_run_diagnostics(run_engine("furqan", configuration))

        bad_status = copy.deepcopy(artifact)
        bad_status["payload"]["execution_status"] = "halted"
        with self.assertRaisesRegex(ArtifactValidationError, "execution_status"):
            validate_artifact(bad_status)

        bad_log = copy.deepcopy(artifact)
        bad_log["payload"]["stability_log"][0]["action"] = "certified"
        with self.assertRaisesRegex(ArtifactValidationError, "action"):
            validate_artifact(bad_log)

        unhashable_action = copy.deepcopy(artifact)
        unhashable_action["payload"]["stability_log"][0]["action"] = ["accept"]
        with self.assertRaisesRegex(ArtifactValidationError, "action"):
            validate_artifact(unhashable_action)

        wrong_producer = copy.deepcopy(artifact)
        wrong_producer["producer"]["engine_id"] = "qalc-core"
        with self.assertRaisesRegex(ArtifactValidationError, "producer.engine_id"):
            validate_artifact(wrong_producer)

    def test_supported_type_registry_is_explicit(self):
        self.assertEqual(len(ARTIFACT_TYPES), 8)
        self.assertIn("qalc.hamiltonian.matrix", ARTIFACT_TYPES)
        self.assertIn("qalc.wavefunction-state", ARTIFACT_TYPES)
        self.assertIn("superatom.radial-eigensystem", ARTIFACT_TYPES)
        self.assertIn("furqan.pde-run-diagnostics", ARTIFACT_TYPES)

    def test_published_json_schema_matches_python_type_registry_and_utc_contract(self):
        schema_path = Path(__file__).resolve().parent / "docs" / "schemas" / "qalc-scientific-artifact-v1.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(
            schema["properties"]["artifact_type"]["enum"], list(ARTIFACT_TYPES)
        )
        self.assertEqual(
            schema["properties"]["created_at_utc"]["pattern"],
            r"(?:Z|\+00:00)$",
        )
        self.assertEqual(
            schema["properties"]["schema"]["const"], ARTIFACT_SCHEMA
        )
        self.assertIn(
            "furqan.pde-run-diagnostics",
            schema["properties"]["artifact_type"]["enum"],
        )
        furqan_rule = next(
            rule for rule in schema["allOf"]
            if rule.get("if", {}).get("properties", {}).get("artifact_type", {}).get("const")
            == "furqan.pde-run-diagnostics"
        )
        self.assertEqual(
            furqan_rule["then"]["properties"]["producer"]["properties"]["engine_id"]["const"],
            "furqan",
        )
        furqan_payload = schema["$defs"]["furqanDiagnosticsPayload"]
        self.assertEqual(furqan_payload["properties"]["stability_log"]["maxItems"], 50)
        status_rules = furqan_payload["allOf"]
        self.assertEqual(
            status_rules[0]["then"]["properties"]["execution_status"]["const"],
            "succeeded",
        )
        self.assertEqual(
            status_rules[1]["then"]["properties"]["execution_status"]["const"],
            "halted",
        )
        self.assertIn("furqan.pde-run-diagnostics", [
            rule.get("if", {}).get("properties", {}).get("artifact_type", {}).get("const")
            for rule in schema["allOf"]
        ])


if __name__ == "__main__":
    unittest.main()
