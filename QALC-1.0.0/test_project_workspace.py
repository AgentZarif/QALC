"""End-to-end tests for the portable local QALC research project workspace."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
import multiprocessing
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path

import qalc_cli
from qalc_engines import (
    ProjectError,
    ProjectWorkspace,
    artifact_sha256,
    run_experiment,
    run_research_workflow,
    superatom_dependencies_available,
)


def experiment_config(experiment_id="project-smoke"):
    return {
        "schema": "qalc.experiment",
        "schema_version": 1,
        "experiment": {
            "id": experiment_id,
            "title": "Portable project smoke experiment",
            "description": "A small QALC Core acceptance run",
        },
        "execution": {"max_workers": 1},
        "tasks": [{
            "id": "core-validation",
            "engine": "qalc-core",
            "config": {
                "model": "periodic_chain",
                "n_sites": 8,
                "steps": 4,
                "dt": 0.02,
            },
        }],
    }


def _add_experiment_in_process(root: str, result: dict) -> str:
    workspace = ProjectWorkspace.open(root)
    try:
        workspace.add_experiment_result(result)
        return "added"
    except ProjectError:
        return "duplicate"


def completed_result(experiment_id="project-smoke"):
    result = run_experiment(experiment_config(experiment_id))
    if result["status"] != "succeeded":
        raise AssertionError(result)
    return result


def workflow_config(workflow_id="project-dag-smoke"):
    return {
        "schema": "qalc.workflow",
        "schema_version": 1,
        "workflow": {
            "id": workflow_id,
            "title": "Project DAG persistence test",
            "description": "Persist a producer, typed artifact and dependent spectral analysis.",
        },
        "execution": {"max_workers": 2},
        "tasks": [
            {
                "id": "core",
                "kind": "engine",
                "engine": "qalc-core",
                "config": {
                    "model": "periodic_chain",
                    "n_sites": 8,
                    "hopping_eV": 0.3,
                    "onsite_eV": -0.1,
                    "lattice_spacing": 1.0,
                    "steps": 3,
                    "dt": 0.02,
                },
            },
            {
                "id": "analysis",
                "kind": "analysis",
                "operation": "diagonalize_hermitian",
                "input": {
                    "task_id": "core",
                    "artifact_type": "qalc.hamiltonian.matrix",
                },
                "depends_on": ["core"],
                "tolerance": 1e-10,
            },
        ],
    }


def completed_workflow(workflow_id="project-dag-smoke"):
    result = run_research_workflow(workflow_config(workflow_id))
    if result["status"] != "succeeded":
        raise AssertionError(result)
    return result


class ProjectWorkspaceTests(unittest.TestCase):
    def test_create_describe_list_and_verify_empty_project(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "research"
            workspace = ProjectWorkspace.create(
                root,
                project_id="topological-materials",
                title="Topological materials project",
                description="Local reproducible research workspace",
            )
            self.assertTrue((root / "qalc-project.json").is_file())
            self.assertEqual(workspace.describe()["project"]["id"], "topological-materials")
            self.assertEqual(workspace.list_experiments(), [])
            self.assertEqual(workspace.verify()["status"], "valid")
            self.assertEqual(ProjectWorkspace.open(root).describe()["experiment_count"], 0)

    def test_add_experiment_preserves_result_ingests_artifact_and_verifies(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="joint-study",
                title="Joint study",
            )
            result = completed_result()
            addition = workspace.add_experiment_result(result)
            self.assertEqual(addition["status"], "added")
            self.assertEqual(addition["experiment_id"], "project-smoke")
            self.assertEqual(addition["artifact_count"], 5)

            entries = workspace.list_experiments()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["status"], "ingested")
            saved_result = workspace.root / entries[0]["result_path"]
            saved_report = workspace.root / entries[0]["ingestion_report_path"]
            self.assertEqual(json.loads(saved_result.read_text(encoding="utf-8")), result)
            report = json.loads(saved_report.read_text(encoding="utf-8"))
            self.assertEqual(report["source_input_sha256"], result["provenance"]["input_sha256"])
            self.assertEqual(report["summary"]["artifact_count"], 5)
            self.assertEqual(workspace.store.verify()["status"], "valid")

            audit = workspace.verify()
            self.assertEqual(audit["status"], "valid", audit)
            self.assertEqual(audit["verified_experiment_count"], 1)
            self.assertEqual(audit["artifact_reference_count"], 5)

    def test_cross_process_writers_serialize_duplicate_experiment_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            ProjectWorkspace.create(
                root,
                project_id="process-serialized",
                title="Process serialization",
            )
            result = completed_result("cross-process-project")
            with ProcessPoolExecutor(
                max_workers=2,
                mp_context=multiprocessing.get_context("spawn"),
            ) as executor:
                outcomes = list(executor.map(
                    _add_experiment_in_process,
                    [str(root)] * 2,
                    [result] * 2,
                ))

            self.assertCountEqual(outcomes, ["added", "duplicate"])
            workspace = ProjectWorkspace.open(root)
            self.assertEqual(len(workspace.list_experiments()), 1)
            self.assertEqual(workspace.verify()["status"], "valid")

    def test_same_process_concurrent_adds_serialize_duplicate_experiment_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="thread-serialized",
                title="Thread serialization",
            )
            result = completed_result()

            def add_once():
                try:
                    return workspace.add_experiment_result(result)["status"]
                except ProjectError:
                    return "duplicate"

            with ThreadPoolExecutor(max_workers=2) as pool:
                outcomes = list(pool.map(lambda _: add_once(), range(2)))
            self.assertCountEqual(outcomes, ["added", "duplicate"])
            self.assertEqual(len(workspace.list_experiments()), 1)
            self.assertEqual(workspace.verify()["status"], "valid")

    def test_duplicate_experiment_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="duplicate-check",
                title="Duplicate check",
            )
            workspace.add_experiment_result(completed_result())
            with self.assertRaisesRegex(ProjectError, "already part of this project"):
                workspace.add_experiment_result(completed_result())

    def test_tampered_result_is_reported_as_corrupt(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="integrity-check",
                title="Integrity check",
            )
            workspace.add_experiment_result(completed_result())
            entry = workspace.list_experiments()[0]
            path = workspace.root / entry["result_path"]
            result = json.loads(path.read_text(encoding="utf-8"))
            result["status"] = "failed"
            path.write_text(json.dumps(result), encoding="utf-8")
            audit = workspace.verify()
            self.assertEqual(audit["status"], "corrupt")
            self.assertEqual(audit["issues"][0]["kind"], "invalid_experiment")

    def test_verify_cross_checks_index_counters_against_ingestion_report(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="counter-check",
                title="Counter consistency check",
            )
            workspace.add_experiment_result(completed_result())
            manifest_path = workspace.manifest_path
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["experiments"][0]["artifact_count"] = 0
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            audit = workspace.verify()
            self.assertEqual(audit["status"], "corrupt")
            self.assertIn(
                "project artifact_count does not match the ingestion report",
                audit["issues"][0]["reason"],
            )

    def test_unindexed_experiment_file_requires_attention(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="orphan-check",
                title="Orphan check",
            )
            unexpected = workspace.experiments_path / "unexpected.json"
            unexpected.write_text("{}", encoding="utf-8")
            audit = workspace.verify()
            self.assertEqual(audit["status"], "attention_required")
            self.assertTrue(any(
                issue["kind"] == "unindexed_project_file"
                for issue in audit["issues"]
            ))

    def test_project_rejects_symlink_root_and_path_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            link = root / "link"
            try:
                link.symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not permitted")
            with self.assertRaisesRegex(ProjectError, "root must not be a symlink"):
                ProjectWorkspace.create(link, project_id="bad", title="Bad")

            workspace = ProjectWorkspace.create(
                root / "project",
                project_id="safe",
                title="Safe",
            )
            with self.assertRaisesRegex(ProjectError, "remain within the project root"):
                workspace._safe_path("../outside.json")

    def test_cli_initializes_runs_lists_and_verifies_one_project(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            config_path = Path(directory) / "experiment.json"
            config_path.write_text(json.dumps(experiment_config()), encoding="utf-8")

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = qalc_cli.main([
                    "project", "init",
                    "--root", str(root),
                    "--id", "cli-project",
                    "--title", "CLI research project",
                ])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "created")

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = qalc_cli.main([
                    "project", "run",
                    "--root", str(root),
                    "--config", str(config_path),
                ])
            self.assertEqual(code, 0)
            run_report = json.loads(stdout.getvalue())
            self.assertEqual(run_report["execution_status"], "succeeded")
            self.assertEqual(run_report["artifact_count"], 5)

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = qalc_cli.main(["project", "list", "--root", str(root)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(stdout.getvalue())["experiment_count"], 1)

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = qalc_cli.main(["project", "verify", "--root", str(root)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "valid")

    def test_cli_add_experiment_ingests_an_existing_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            input_path = Path(directory) / "result.json"
            ProjectWorkspace.create(
                root,
                project_id="add-cli",
                title="Add CLI test",
            )
            input_path.write_text(json.dumps(completed_result()), encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = qalc_cli.main([
                    "project", "add-experiment",
                    "--root", str(root),
                    "--input", str(input_path),
                ])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(output.getvalue())["status"], "added")
            self.assertEqual(ProjectWorkspace.open(root).verify()["status"], "valid")

    def test_manifest_older_v1_without_workflows_index_remains_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "legacy-project"
            ProjectWorkspace.create(
                root,
                project_id="legacy-v1",
                title="Legacy project",
            )
            manifest_path = root / "qalc-project.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.pop("workflows", None)
            manifest["layout"].pop("workflows_directory", None)
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            workspace = ProjectWorkspace.open(root)
            self.assertEqual(workspace.list_workflows(), [])
            self.assertEqual(workspace.describe()["workflow_count"], 0)
            self.assertEqual(workspace.verify()["status"], "valid")

    def test_halted_furqan_engine_result_is_preserved_and_verified(self):
        from unittest import mock
        from qalc_engines import run_research_workflow

        halted = {
            "schema": "qalc.engine-run-result",
            "schema_version": 1,
            "execution_status": "halted",
            "halted_reason": "step budget exhausted",
            "engine": {"id": "furqan", "version": "1.2.0"},
            "native_result": {
                "schema": "furqan.experiment-report",
                "schema_version": 1,
                "report": {"completed": False, "halted_reason": "step budget exhausted"},
            },
            "provenance": {
                "input_configuration": {
                    "solver_name": "navier_stokes",
                    "params": {"nx": 16, "ny": 16},
                    "total_time": 0.01,
                    "target_dt": 0.001,
                    "rel_tol": 0.0001,
                    "max_steps": 10,
                },
            },
        }
        halted["provenance"]["configuration_sha256"] = hashlib.sha256(
            json.dumps(
                halted["provenance"]["input_configuration"],
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        request = {
            "schema": "qalc.workflow",
            "schema_version": 1,
            "workflow": {"id": "halted-furqan-project", "title": "Halted Furqan project"},
            "execution": {"max_workers": 1},
            "tasks": [{
                "id": "furqan-run",
                "kind": "engine",
                "engine": "furqan",
                "config": halted["provenance"]["input_configuration"],
            }],
        }
        with mock.patch("qalc_engines.research_workflow.run_engine_in_workflow", return_value=halted):
            result = run_research_workflow(request)

        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="halted-furqan-project",
                title="Halted Furqan project",
            )
            added = workspace.add_workflow_result(result)
            self.assertEqual(added["workflow_status"], "failed")
            stored_result = json.loads(
                (workspace.root / "workflows" / "halted-furqan-project" / "result.json").read_text(encoding="utf-8")
            )
            task = stored_result["tasks"][0]
            self.assertIn("engine_result_sha256", task)
            self.assertEqual(task["engine_result"], halted)
            audit = workspace.verify()
            self.assertEqual(audit["status"], "valid", audit)
            self.assertEqual(audit["verified_workflow_count"], 1)

            missing_error = json.loads(json.dumps(result))
            missing_error["tasks"][0].pop("error")
            invalid_workspace = ProjectWorkspace.create(
                Path(directory) / "invalid-project",
                project_id="invalid-halted-record",
                title="Invalid halted record",
            )
            with self.assertRaisesRegex(ProjectError, "missing its structured error"):
                invalid_workspace.add_workflow_result(missing_error)

            unpaired_result = json.loads(json.dumps(result))
            unpaired_result["tasks"][0].pop("engine_result_sha256")
            unpaired_workspace = ProjectWorkspace.create(
                Path(directory) / "unpaired-project",
                project_id="unpaired-halted-record",
                title="Unpaired halted result",
            )
            with self.assertRaisesRegex(ProjectError, "must preserve both result and result hash"):
                unpaired_workspace.add_workflow_result(unpaired_result)

            stored_task = stored_result["tasks"][0]
            stored_task["engine_result"]["halted_reason"] = "tampered after persistence"
            result_bytes = json.dumps(
                stored_result, ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False,
            ).encode("utf-8")
            (workspace.root / "workflows" / "halted-furqan-project" / "result.json").write_bytes(
                result_bytes
            )
            manifest_path = workspace.root / workspace.manifest_name
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["workflows"][0]["result_sha256"] = hashlib.sha256(result_bytes).hexdigest()
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            tampered_audit = workspace.verify()
            self.assertEqual(tampered_audit["status"], "corrupt")
            self.assertTrue(any(
                "engine-result hash mismatch" in issue.get("reason", "")
                for issue in tampered_audit["issues"]
            ))

    def test_add_workflow_persists_all_dag_artifacts_and_verifies_lineage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            workspace = ProjectWorkspace.create(
                root,
                project_id="workflow-persistence",
                title="Workflow persistence project",
            )
            result = completed_workflow()
            addition = workspace.add_workflow_result(result)
            self.assertEqual(addition["status"], "added")
            self.assertEqual(addition["workflow_id"], "project-dag-smoke")
            self.assertEqual(addition["workflow_status"], "succeeded")
            self.assertEqual(addition["artifact_count"], 5)
            self.assertEqual(len(workspace.list_workflows()), 1)

            entry = workspace.list_workflows()[0]
            stored = json.loads(
                (workspace.root / entry["result_path"]).read_text(encoding="utf-8")
            )
            self.assertEqual(stored, result)
            producer = next(task for task in stored["tasks"] if task["task_id"] == "core")
            consumer = next(task for task in stored["tasks"] if task["task_id"] == "analysis")
            produced_h = next(
                item for item in producer["artifacts"]
                if item["artifact_type"] == "qalc.hamiltonian.matrix"
            )
            self.assertEqual(consumer["input"]["artifact_id"], produced_h["artifact_id"])
            self.assertEqual(consumer["input"]["artifact_sha256"], produced_h["artifact_sha256"])
            self.assertEqual(len(workspace.store.list()), 5)
            self.assertEqual(workspace.store.verify()["status"], "valid")

            audit = workspace.verify()
            self.assertEqual(audit["status"], "valid", audit)
            self.assertEqual(audit["workflow_count"], 1)
            self.assertEqual(audit["verified_workflow_count"], 1)
            self.assertEqual(audit["artifact_reference_count"], 5)

    def test_workflow_add_rejects_a_tampered_consumer_artifact_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="workflow-lineage-check",
                title="Workflow lineage check",
            )
            result = completed_workflow("workflow-lineage")
            consumer = next(task for task in result["tasks"] if task["kind"] == "analysis")
            consumer["input"]["artifact_sha256"] = "f" * 64
            with self.assertRaisesRegex(ProjectError, "input artifact reference mismatch"):
                workspace.add_workflow_result(result)
            self.assertEqual(workspace.list_workflows(), [])
            self.assertEqual(workspace.store.list(), [])
            self.assertFalse(
                (workspace.workflows_path / "workflow-lineage" / "result.json").exists()
            )

    def test_project_rejects_analysis_input_specification_changed_after_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="analysis-input-spec",
                title="Analysis input specification",
            )
            result = completed_workflow("analysis-input-spec-dag")
            analysis = next(task for task in result["tasks"] if task["kind"] == "analysis")
            analysis["input"]["task_id"] = "unrelated-producer"
            with self.assertRaisesRegex(ProjectError, "input specification does not match"):
                workspace.add_workflow_result(result)
            self.assertEqual(workspace.list_workflows(), [])
            self.assertEqual(workspace.store.list(), [])

    def test_project_rejects_analysis_tolerance_changed_after_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="analysis-tolerance",
                title="Analysis tolerance",
            )
            result = completed_workflow("analysis-tolerance-dag")
            analysis = next(task for task in result["tasks"] if task["kind"] == "analysis")
            analysis["validation"]["requested_tolerance"] = 1e-8
            with self.assertRaisesRegex(ProjectError, "requested tolerance does not match"):
                workspace.add_workflow_result(result)
            self.assertEqual(workspace.list_workflows(), [])
            self.assertEqual(workspace.store.list(), [])

    def test_workflow_project_rejects_engine_result_with_rehashed_but_wrong_config(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="engine-config-provenance",
                title="Engine config provenance",
            )
            result = completed_workflow("config-provenance-dag")
            engine_task = next(
                task for task in result["tasks"]
                if task.get("kind") == "engine"
            )
            engine_result = engine_task["engine_result"]
            normalized = engine_result["provenance"]["input_configuration"]
            normalized["n_sites"] = 9
            canonical_configuration = json.dumps(
                normalized, ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False,
            ).encode("utf-8")
            engine_result["provenance"]["configuration_sha256"] = hashlib.sha256(
                canonical_configuration
            ).hexdigest()
            canonical_engine_result = json.dumps(
                engine_result, ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False,
            ).encode("utf-8")
            engine_task["engine_result_sha256"] = hashlib.sha256(
                canonical_engine_result
            ).hexdigest()

            with self.assertRaisesRegex(ProjectError, "does not contain its declared input"):
                workspace.add_workflow_result(result)
            self.assertEqual(workspace.list_workflows(), [])
            self.assertEqual(workspace.store.list(), [])

    def test_project_persists_and_verifies_furqan_diagnostics_artifact(self):
        request = {
            "schema": "qalc.workflow",
            "schema_version": 1,
            "workflow": {
                "id": "furqan-project-diagnostics",
                "title": "Furqan diagnostics project persistence",
            },
            "execution": {"max_workers": 1},
            "tasks": [{
                "id": "furqan-gray-scott",
                "kind": "engine",
                "engine": "furqan",
                "config": {
                    "solver_name": "reaction_diffusion",
                    "params": {"nx": 16, "ny": 16},
                    "total_time": 0.001,
                    "target_dt": 0.0001,
                    "max_steps": 100,
                },
            }],
        }
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="furqan-project-diagnostics",
                title="Furqan diagnostics project",
            )
            result = run_research_workflow(request)
            self.assertEqual(result["status"], "succeeded", result)
            task = result["tasks"][0]
            self.assertEqual(
                [item["artifact_type"] for item in task["artifacts"]],
                ["furqan.pde-run-diagnostics"],
            )

            addition = workspace.add_workflow_result(result)
            self.assertEqual(addition["workflow_status"], "succeeded")
            self.assertEqual(addition["artifact_count"], 1)
            stored = workspace.store.list()
            self.assertEqual(len(stored), 1)
            self.assertEqual(stored[0]["artifact_type"], "furqan.pde-run-diagnostics")
            audit = workspace.verify()
            self.assertEqual(audit["status"], "valid", audit)
            self.assertEqual(audit["verified_workflow_count"], 1)
            self.assertEqual(audit["artifact_reference_count"], 1)

    @unittest.skipUnless(
        superatom_dependencies_available(),
        "install qalc[superatom] to test Superatom workflow project persistence",
    )
    def test_project_verifies_superatom_engine_normalized_configuration(self):
        configuration = {
            "schema_version": 1,
            "study": {
                "title": "Superatom project provenance check",
                "tags": ["project", "provenance"],
            },
            "model": {
                "A": 1.0,
                "B": 1.0,
                "M": 4.75,
                "units": {
                    "energy": "eV",
                    "length": "nm",
                    "convention": "hbar=1",
                },
            },
            "calculations": [{
                "id": "residual-check",
                "operation": "residual",
                "parameters": {
                    "energy": 0.0,
                    "j": 0.5,
                    "parity": 1,
                    "radius": 1.5,
                },
            }],
        }
        request = {
            "schema": "qalc.workflow",
            "schema_version": 1,
            "workflow": {
                "id": "superatom-project-run",
                "title": "Superatom workflow project check",
            },
            "execution": {"max_workers": 1},
            "tasks": [{
                "id": "superatom-residual",
                "kind": "engine",
                "engine": "superatom-ti",
                "config": configuration,
            }],
        }
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="superatom-project-check",
                title="Superatom project check",
            )
            result = run_research_workflow(request)
            self.assertEqual(result["tasks"][0]["status"], "succeeded")
            addition = workspace.add_workflow_result(result)
            self.assertEqual(addition["workflow_status"], "partial_failure")
            self.assertEqual(addition["artifact_count"], 0)
            audit = workspace.verify()
            self.assertEqual(audit["status"], "valid", audit)
            self.assertEqual(audit["verified_workflow_count"], 1)

    def test_project_rejects_analysis_output_with_wrong_parent_artifact_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="analysis-parent-integrity",
                title="Analysis parent integrity",
            )
            result = completed_workflow("analysis-parent-dag")
            analysis = next(task for task in result["tasks"] if task["kind"] == "analysis")
            output = next(
                item for item in analysis["artifacts"]
                if item["artifact_type"] == "qalc.eigensystem"
            )
            output["artifact"]["provenance"]["notes"] = "Derived from an unrelated parent record."
            output["artifact_sha256"] = artifact_sha256(output["artifact"])
            with self.assertRaisesRegex(ProjectError, "does not preserve its parent SHA-256"):
                workspace.add_workflow_result(result)
            self.assertEqual(workspace.list_workflows(), [])
            self.assertEqual(workspace.store.list(), [])

    def test_project_manifest_rejects_non_string_workflow_status(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="bad-manifest-status",
                title="Bad manifest status",
            )
            result = completed_workflow("bad-status-workflow")
            workspace.add_workflow_result(result)
            manifest_path = workspace.root / workspace.manifest_name
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["workflows"][0]["status"] = []
            manifest_path.write_text(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ProjectError, "status is unsupported"):
                workspace.verify()

    def test_project_verify_detects_tampered_saved_workflow_result(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ProjectWorkspace.create(
                Path(directory) / "project",
                project_id="workflow-integrity",
                title="Workflow integrity",
            )
            workspace.add_workflow_result(completed_workflow("workflow-integrity-dag"))
            entry = workspace.list_workflows()[0]
            result_path = workspace.root / entry["result_path"]
            result = json.loads(result_path.read_text(encoding="utf-8"))
            result["status"] = "failed"
            result_path.write_text(json.dumps(result), encoding="utf-8")
            audit = workspace.verify()
            self.assertEqual(audit["status"], "corrupt")
            self.assertTrue(any(
                issue["kind"] == "invalid_workflow"
                for issue in audit["issues"]
            ))

    def test_cli_runs_lists_and_verifies_a_workflow_in_project(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            config_path = Path(directory) / "workflow.json"
            config_path.write_text(json.dumps(workflow_config()), encoding="utf-8")
            ProjectWorkspace.create(
                root,
                project_id="workflow-cli-project",
                title="Workflow CLI project",
            )

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = qalc_cli.main([
                    "project", "run-workflow",
                    "--root", str(root),
                    "--config", str(config_path),
                ])
            self.assertEqual(code, 0)
            summary = json.loads(output.getvalue())
            self.assertEqual(summary["status"], "saved")
            self.assertEqual(summary["artifact_count"], 5)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = qalc_cli.main([
                    "project", "list-workflows",
                    "--root", str(root),
                ])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(output.getvalue())["workflow_count"], 1)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = qalc_cli.main(["project", "verify", "--root", str(root)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(output.getvalue())["verified_workflow_count"], 1)

    def test_cli_adds_an_existing_workflow_result_to_project(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            input_path = Path(directory) / "workflow-result.json"
            ProjectWorkspace.create(
                root,
                project_id="workflow-add-existing",
                title="Add existing workflow",
            )
            input_path.write_text(json.dumps(completed_workflow("workflow-add-existing-dag")), encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = qalc_cli.main([
                    "project", "add-workflow",
                    "--root", str(root),
                    "--input", str(input_path),
                ])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(output.getvalue())["status"], "added")
            self.assertEqual(ProjectWorkspace.open(root).verify()["status"], "valid")

    def test_project_manifest_schema_matches_project_contract(self):
        schema_path = (
            Path(__file__).resolve().parent
            / "docs" / "schemas"
            / "qalc-research-project-v1.schema.json"
        )
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(schema["properties"]["schema"]["const"], "qalc.research-project")
        self.assertEqual(schema["properties"]["schema_version"]["const"], 1)
        self.assertFalse(schema["additionalProperties"])
        self.assertIn("workflows", schema["properties"])
        self.assertEqual(
            schema["properties"]["workflows"]["items"]["properties"]["status"]["enum"],
            ["succeeded", "partial_failure", "failed"],
        )
        self.assertEqual(
            schema["properties"]["experiments"]["items"]["properties"]["artifact_refs"]["items"]["properties"]["artifact_type"]["enum"],
            [
                "qalc.hamiltonian.matrix",
                "qalc.eigensystem",
                "qalc.spectrum",
                "qalc.observable-series",
                "qalc.wavefunction-state",
                "superatom.radial-eigensystem",
                "qalc.validation-report",
                "furqan.pde-run-diagnostics",
            ],
        )
        self.assertEqual(
            schema["properties"]["workflows"]["items"]["properties"]["artifact_refs"]["items"]["properties"]["artifact_type"]["enum"],
            [
                "qalc.hamiltonian.matrix",
                "qalc.eigensystem",
                "qalc.spectrum",
                "qalc.observable-series",
                "qalc.wavefunction-state",
                "superatom.radial-eigensystem",
                "qalc.validation-report",
                "furqan.pde-run-diagnostics",
            ],
        )
        self.assertIn("workflows", schema["properties"])
        self.assertEqual(
            schema["properties"]["workflows"]["items"]["properties"]["status"]["enum"],
            ["succeeded", "partial_failure", "failed"],
        )


if __name__ == "__main__":
    unittest.main()
