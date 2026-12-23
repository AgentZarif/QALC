"""Tests for the dependency-aware QALC research workflow DAG."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import qalc_cli
from fastapi.testclient import TestClient
from main_api import app
from qalc_engines.result_status import native_execution_halt_message
from qalc_engines import (
    EngineError,
    WORKFLOW_RESULT_SCHEMA,
    WORKFLOW_SCHEMA,
    run_research_workflow,
)


def periodic_chain_workflow(*, reverse_manifest_order=True):
    producer = {
        "id": "core-periodic-chain",
        "kind": "engine",
        "engine": "qalc-core",
        "config": {
            "model": "periodic_chain",
            "n_sites": 8,
            "hopping_eV": 0.35,
            "onsite_eV": -0.12,
            "lattice_spacing": 1.5,
            "steps": 4,
            "dt": 0.02,
        },
    }
    analysis = {
        "id": "analyze-spectrum",
        "kind": "analysis",
        "operation": "diagonalize_hermitian",
        "input": {
            "task_id": "core-periodic-chain",
            "artifact_type": "qalc.hamiltonian.matrix",
        },
        "depends_on": ["core-periodic-chain"],
        "tolerance": 1e-10,
    }
    tasks = [analysis, producer] if reverse_manifest_order else [producer, analysis]
    return {
        "schema": "qalc.workflow",
        "schema_version": 1,
        "workflow": {
            "id": "periodic-chain-analysis",
            "title": "Periodic chain to typed spectrum",
            "description": "Run QALC Core, then analyze its verified Hamiltonian artifact.",
            "tags": ["dag", "typed-artifacts", "periodic-chain"],
        },
        "execution": {"max_workers": 2},
        "tasks": tasks,
    }


class NativeExecutionStatusTests(unittest.TestCase):
    def test_malformed_status_type_does_not_raise(self) -> None:
        self.assertIsNone(native_execution_halt_message({"execution_status": []}))
        self.assertEqual(
            native_execution_halt_message({
                "native_result": {"report": {"completed": False}},
            }),
            "native engine report completed=false",
        )
        self.assertEqual(
            native_execution_halt_message({"execution_status": "halted"}),
            "engine reported execution_status='halted'",
        )


class ResearchWorkflowValidationTests(unittest.TestCase):
    def test_schema_constants_and_public_exports_are_stable(self):
        self.assertEqual(WORKFLOW_SCHEMA, "qalc.workflow")
        self.assertEqual(WORKFLOW_RESULT_SCHEMA, "qalc.workflow-run-result")

    def test_unknown_dependency_is_rejected_before_engine_execution(self):
        request = periodic_chain_workflow()
        request["tasks"][0]["depends_on"] = ["core-periodic-chain", "missing-task"]
        with self.assertRaisesRegex(EngineError, "unknown task"):
            run_research_workflow(request)

    def test_dependency_cycle_is_rejected_before_execution(self):
        request = {
            "schema": "qalc.workflow",
            "schema_version": 1,
            "tasks": [
                {
                    "id": "first",
                    "kind": "engine",
                    "engine": "qalc-core",
                    "config": {"model": "periodic_chain", "n_sites": 8, "steps": 2, "dt": 0.02},
                    "depends_on": ["second"],
                },
                {
                    "id": "second",
                    "kind": "engine",
                    "engine": "qalc-core",
                    "config": {"model": "periodic_chain", "n_sites": 8, "steps": 2, "dt": 0.02},
                    "depends_on": ["first"],
                },
            ],
        }
        with self.assertRaisesRegex(EngineError, "contains a cycle"):
            run_research_workflow(request)

    def test_analysis_must_depend_on_its_declared_artifact_producer(self):
        request = periodic_chain_workflow()
        request["tasks"][0]["depends_on"] = []
        with self.assertRaisesRegex(EngineError, "must depend on its Hamiltonian source"):
            run_research_workflow(request)

    def test_only_declared_hamiltonian_artifact_type_is_accepted_in_v1(self):
        request = periodic_chain_workflow()
        request["tasks"][0]["input"]["artifact_type"] = "qalc.wavefunction-state"
        with self.assertRaisesRegex(EngineError, "currently requires input artifact_type"):
            run_research_workflow(request)

    def test_analysis_operation_and_tolerance_are_validated(self):
        request = periodic_chain_workflow()
        request["tasks"][0]["operation"] = "arbitrary_python"
        with self.assertRaisesRegex(EngineError, "unsupported operation"):
            run_research_workflow(request)
        request = periodic_chain_workflow()
        request["tasks"][0]["tolerance"] = 0
        with self.assertRaisesRegex(EngineError, "finite and positive"):
            run_research_workflow(request)

    def test_non_json_mapping_shapes_and_unhashable_task_kind_are_rejected(self):
        request = periodic_chain_workflow()
        request["tasks"][1]["kind"] = []
        with self.assertRaisesRegex(EngineError, "kind must be"):
            run_research_workflow(request)

        request = periodic_chain_workflow()
        request["tasks"][1]["config"][1] = "non-string key"
        with self.assertRaisesRegex(EngineError, "object keys must be strings"):
            run_research_workflow(request)

        request = periodic_chain_workflow()
        request["tasks"][1]["config"]["extension"] = (1, 2)
        with self.assertRaisesRegex(EngineError, "non-JSON value"):
            run_research_workflow(request)

    def test_oversized_analysis_tolerance_is_rejected_without_overflow(self):
        request = periodic_chain_workflow()
        request["tasks"][0]["tolerance"] = 10 ** 1000
        with self.assertRaisesRegex(EngineError, "tolerance must be finite and positive"):
            run_research_workflow(request)

    def test_task_cap_and_worker_cap_are_enforced(self):
        request = periodic_chain_workflow()
        request["execution"]["max_workers"] = 5
        with self.assertRaisesRegex(EngineError, "max_workers"):
            run_research_workflow(request)


class ResearchWorkflowExecutionTests(unittest.TestCase):
    def test_manifest_order_is_preserved_while_dag_runs_in_dependency_order(self):
        request = periodic_chain_workflow(reverse_manifest_order=True)
        report = run_research_workflow(request)
        self.assertEqual(report["schema"], WORKFLOW_RESULT_SCHEMA)
        self.assertEqual(report["status"], "succeeded")
        self.assertEqual(
            [item["task_id"] for item in report["tasks"]],
            ["analyze-spectrum", "core-periodic-chain"],
        )
        self.assertEqual(
            report["provenance"]["task_order"],
            ["analyze-spectrum", "core-periodic-chain"],
        )
        self.assertEqual(
            report["provenance"]["dependencies"]["analyze-spectrum"],
            ["core-periodic-chain"],
        )

        analysis = report["tasks"][0]
        producer = report["tasks"][1]
        self.assertEqual(analysis["status"], "succeeded")
        self.assertEqual(producer["status"], "succeeded")
        self.assertEqual(analysis["input"]["task_id"], producer["task_id"])
        self.assertEqual(analysis["input"]["artifact_type"], "qalc.hamiltonian.matrix")
        self.assertEqual(len(analysis["input"]["artifact_sha256"]), 64)

        spectrum = next(
            item for item in analysis["artifacts"]
            if item["artifact_type"] == "qalc.spectrum"
        )
        eigensystem = next(
            item for item in analysis["artifacts"]
            if item["artifact_type"] == "qalc.eigensystem"
        )
        self.assertEqual(len(spectrum["artifact"]["payload"]["energy_values"]), 8)
        self.assertEqual(len(eigensystem["artifact"]["payload"]["eigenvectors"]), 8)
        self.assertLess(
            analysis["validation"]["eigenpair_relative_frobenius_residual"],
            1e-10,
        )
        producer_hamiltonian = next(
            item for item in producer["artifacts"]
            if item["artifact_type"] == "qalc.hamiltonian.matrix"
        )
        self.assertEqual(
            producer_hamiltonian["artifact_sha256"],
            analysis["input"]["artifact_sha256"],
        )
        self.assertEqual(
            eigensystem["artifact"]["provenance"]["parent_artifact_ids"],
            [producer_hamiltonian["artifact_id"]],
        )

    def test_failed_engine_task_skips_dependent_analysis(self):
        request = periodic_chain_workflow(reverse_manifest_order=False)
        request["tasks"][0]["config"]["model"] = "unsupported-model"
        report = run_research_workflow(request)
        self.assertEqual(report["status"], "failed")
        producer = next(item for item in report["tasks"] if item["task_id"] == "core-periodic-chain")
        analysis = next(item for item in report["tasks"] if item["task_id"] == "analyze-spectrum")
        self.assertEqual(producer["status"], "failed")
        self.assertEqual(analysis["status"], "skipped")
        self.assertEqual(analysis["skipped"][0]["reason"], "dependency_failed")
        self.assertEqual(analysis["skipped"][0]["dependencies"], ["core-periodic-chain"])

    def test_unsupported_core_basis_produces_analysis_failure_not_a_guessed_conversion(self):
        request = periodic_chain_workflow(reverse_manifest_order=False)
        request["tasks"][0]["config"] = {
            "model": "mackay_peierls",
            "order": 1,
            "steps": 2,
            "dt": 0.02,
        }
        report = run_research_workflow(request)
        producer = next(item for item in report["tasks"] if item["task_id"] == "core-periodic-chain")
        analysis = next(item for item in report["tasks"] if item["task_id"] == "analyze-spectrum")
        self.assertEqual(producer["status"], "succeeded")
        self.assertTrue(any(
            skip["reason"] == "unsupported_qalc_core_model_artifacts"
            for skip in producer["skipped"]
        ))
        self.assertEqual(analysis["status"], "failed")
        self.assertIn("did not publish", analysis["error"]["message"])
        self.assertEqual(report["status"], "partial_failure")

    def test_halted_native_engine_is_failed_preserved_and_blocks_dependents(self):
        request = {
            "schema": "qalc.workflow",
            "schema_version": 1,
            "workflow": {"id": "halted-furqan-dag", "title": "Halted Furqan workflow"},
            "execution": {"max_workers": 2},
            "tasks": [
                {
                    "id": "furqan-simulation",
                    "kind": "engine",
                    "engine": "furqan",
                    "config": {
                        "solver_name": "navier_stokes",
                        "params": {"nx": 16, "ny": 16},
                        "total_time": 0.01,
                        "target_dt": 0.001,
                        "max_steps": 10,
                    },
                },
                {
                    "id": "downstream-core",
                    "kind": "engine",
                    "engine": "qalc-core",
                    "config": {"model": "periodic_chain", "n_sites": 8, "steps": 2, "dt": 0.02},
                    "depends_on": ["furqan-simulation"],
                },
            ],
        }
        halted = {
            "schema": "qalc.engine-run-result",
            "schema_version": 1,
            "execution_status": "halted",
            "halted_reason": "Furqan step budget exhausted",
            "engine": {"id": "furqan", "version": "1.2.0"},
            "native_result": {
                "schema": "furqan.experiment-report",
                "schema_version": 1,
                "report": {
                    "completed": False,
                    "halted_reason": "Furqan step budget exhausted",
                },
            },
            "provenance": {
                "configuration_sha256": "0" * 64,
                "input_configuration": request["tasks"][0]["config"],
            },
        }
        with mock.patch(
            "qalc_engines.research_workflow.run_engine_in_workflow",
            return_value=halted,
        ) as engine:
            report = run_research_workflow(request)

        self.assertEqual(engine.call_count, 1)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["execution"]["failed_tasks"], 1)
        failed = report["tasks"][0]
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["error"]["type"], "EngineExecutionHalted")
        self.assertEqual(failed["engine_result"], halted)
        self.assertEqual(len(failed["engine_result_sha256"]), 64)
        self.assertEqual(report["tasks"][1]["status"], "skipped")
        self.assertEqual(
            report["tasks"][1]["skipped"][0]["dependencies"],
            ["furqan-simulation"],
        )

    def test_unsupported_model_artifact_skip_is_reflected_in_overall_status(self):
        request = {
            "schema": "qalc.workflow",
            "schema_version": 1,
            "workflow": {"id": "unsupported-basis-check", "title": "Unsupported basis check"},
            "tasks": [{
                "id": "mackay-core",
                "kind": "engine",
                "engine": "qalc-core",
                "config": {"model": "mackay_peierls", "order": 1, "steps": 2, "dt": 0.02},
            }],
        }
        report = run_research_workflow(request)
        self.assertEqual(report["status"], "partial_failure")
        self.assertEqual(report["tasks"][0]["status"], "succeeded")
        self.assertEqual(report["execution"]["artifact_skipped_count"], 1)
        self.assertEqual(report["execution"]["artifact_error_count"], 0)

    def test_workflow_does_not_claim_physical_coupling(self):
        report = run_research_workflow(periodic_chain_workflow())
        self.assertTrue(report["scientific_scope"]["typed_artifact_inputs"])
        self.assertFalse(report["scientific_scope"]["physical_coupling_implied"])

    def test_input_manifest_fingerprint_is_reproducibly_calculated(self):
        request = periodic_chain_workflow()
        report = run_research_workflow(request)
        canonical = json.dumps(
            report["provenance"]["input_manifest"],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        import hashlib
        expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.assertEqual(report["provenance"]["input_sha256"], expected)


class ResearchWorkflowInterfaceTests(unittest.TestCase):
    def test_local_api_runs_typed_artifact_dependency_workflow(self):
        with TestClient(app) as client:
            response = client.post("/workflows/run", json=periodic_chain_workflow())
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["schema"], "qalc.workflow-run-result")
        self.assertEqual(body["status"], "succeeded")
        self.assertEqual(body["execution"]["task_count"], 2)

    def test_cli_runs_a_dependency_aware_workflow_and_writes_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "workflow.json"
            output_path = root / "workflow-result.json"
            config_path.write_text(
                json.dumps(periodic_chain_workflow()),
                encoding="utf-8",
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = qalc_cli.main([
                    "workflow", "run",
                    "--config", str(config_path),
                    "--output", str(output_path),
                ])
            self.assertEqual(code, 0)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "succeeded")
            self.assertEqual(report["schema"], "qalc.workflow-run-result")
            self.assertEqual(stdout.getvalue(), "")

    def test_published_workflow_schemas_match_python_contract(self):
        root = Path(__file__).resolve().parent / "docs" / "schemas"
        input_schema = json.loads((root / "qalc-workflow-v1.schema.json").read_text(encoding="utf-8"))
        result_schema = json.loads((root / "qalc-workflow-run-result-v1.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(input_schema["properties"]["schema"]["const"], WORKFLOW_SCHEMA)
        self.assertEqual(input_schema["properties"]["schema_version"]["const"], 1)
        self.assertEqual(result_schema["properties"]["schema"]["const"], WORKFLOW_RESULT_SCHEMA)
        self.assertEqual(result_schema["properties"]["schema_version"]["const"], 1)
        engine_variant = next(
            variant
            for variant in input_schema["properties"]["tasks"]["items"]["oneOf"]
            if variant["properties"]["kind"]["const"] == "engine"
        )
        self.assertEqual(
            set(engine_variant["properties"]["engine"]["enum"]),
            {"qalc-core", "furqan", "superatom-ti"},
        )
        self.assertIn("artifact_skipped_count", result_schema["properties"]["execution"]["required"])
        self.assertIn("artifact_error_count", result_schema["properties"]["execution"]["required"])
        self.assertIn(
            "furqan",
            result_schema["properties"]["tasks"]["items"]["properties"]["engine_id"]["enum"],
        )
        conditions = result_schema["allOf"]
        self.assertTrue(any(
            condition.get("if", {}).get("properties", {}).get("kind", {}).get("const") == "engine"
            and "engine_id" in condition.get("then", {}).get("required", [])
            for condition in conditions
        ))
        self.assertTrue(any(
            condition.get("if", {}).get("required") == ["engine_result"]
            and "engine_result_sha256" in condition.get("then", {}).get("required", [])
            for condition in conditions
        ))
        self.assertTrue(any(
            condition.get("if", {}).get("required") == ["engine_result_sha256"]
            and "engine_result" in condition.get("then", {}).get("required", [])
            for condition in conditions
        ))


if __name__ == "__main__":
    unittest.main()
