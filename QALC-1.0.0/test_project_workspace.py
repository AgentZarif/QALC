"""End-to-end tests for the portable local QALC research project workspace."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import qalc_cli
from qalc_engines import ProjectError, ProjectWorkspace, run_experiment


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


def completed_result(experiment_id="project-smoke"):
    result = run_experiment(experiment_config(experiment_id))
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
            self.assertEqual(addition["artifact_count"], 1)

            entries = workspace.list_experiments()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["status"], "ingested")
            saved_result = workspace.root / entries[0]["result_path"]
            saved_report = workspace.root / entries[0]["ingestion_report_path"]
            self.assertEqual(json.loads(saved_result.read_text(encoding="utf-8")), result)
            report = json.loads(saved_report.read_text(encoding="utf-8"))
            self.assertEqual(report["source_input_sha256"], result["provenance"]["input_sha256"])
            self.assertEqual(report["summary"]["artifact_count"], 1)
            self.assertEqual(workspace.store.verify()["status"], "valid")

            audit = workspace.verify()
            self.assertEqual(audit["status"], "valid", audit)
            self.assertEqual(audit["verified_experiment_count"], 1)
            self.assertEqual(audit["artifact_reference_count"], 1)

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
            self.assertEqual(run_report["artifact_count"], 1)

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


if __name__ == "__main__":
    unittest.main()
