"""Tests for auditable experiment-to-artifact-store ingestion."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import qalc_cli
from qalc_engines import (
    ArtifactIngestionError,
    INGESTION_SCHEMA,
    INGESTION_SCHEMA_VERSION,
    ARTIFACT_TYPES,
    ArtifactStore,
    ingest_experiment_artifacts,
    run_experiment,
    superatom_dependencies_available,
)


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def core_engine_result():
    """Use an actual QALC Core run so its native state and metadata are complete."""
    from qalc_engines import run_engine

    return run_engine(
        "qalc-core",
        {
            "model": "periodic_chain",
            "n_sites": 8,
            "steps": 3,
            "dt": 0.02,
        },
    )

def superatom_engine_result(*, include_unsupported=True):
    input_configuration = {
        "schema_version": 1,
        "study": {"title": "Ingestion fixture"},
        "model": {
            "A": 1.0,
            "B": 1.0,
            "M": 4.75,
            "units": {"energy": "eV", "length": "nm", "convention": "hbar=1"},
        },
        "calculations": [{
            "id": "radial-states",
            "operation": "fd_eigensystem",
            "parameters": {
                "j": 0.5,
                "parity": 1,
                "radius": 1.5,
                "energy_min": -0.3,
                "energy_max": 0.3,
                "n": 3,
            },
        }],
    }
    if include_unsupported:
        input_configuration["calculations"].append({
            "id": "unsupported-spectrum",
            "operation": "fd_spectrum",
            "parameters": {"j": 0.5, "parity": 1, "radius": 1.5, "n": 3},
        })
    config_hash = sha256(input_configuration)
    calculations = [{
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
                "boundary_condition": "Dirichlet hard wall",
            },
            "basis": {
                "ordering": "(a(r_1), b(r_1), a(r_2), b(r_2), ...)",
                "normalization": "h*sum_i(|a_i|^2+|b_i|^2)=1",
            },
            "radial_grid": [0.375, 0.75, 1.125],
            "energies": [-0.1],
            "states": [{
                "component_a": [0.1, 0.2, 0.3],
                "component_b": [0.3, 0.2, 0.1],
            }],
        },
    }]
    if include_unsupported:
        calculations.append({
            "id": "unsupported-spectrum",
            "operation": "fd_spectrum",
            "execution_status": "completed",
            "model": {
                "parameters": {"A": 1.0, "B": 1.0, "M": 4.75},
                "units": {"energy": "eV", "length": "nm"},
            },
            "result": {"status": "states_found"},
        })
    return {
        "schema": "qalc.engine-run-result",
        "schema_version": 1,
        "engine": {
            "id": "superatom-ti",
            "name": "Superatom TI Toolkit",
            "version": "0.14.0",
        },
        "provenance": {"configuration_sha256": config_hash},
        "native_result": {
            "schema": "superatom.run-results",
            "schema_version": 1,
            "report": {
                "software": {"version": "0.14.0"},
                "provenance": {
                    "config_sha256": config_hash,
                    "input_configuration": input_configuration,
                    "executed_at_utc": "2026-12-20T00:00:00+00:00",
                },
                "calculations": calculations,
            },
        },
    }


def experiment_result(*, include_unsupported=True):
    core = core_engine_result()
    superatom = superatom_engine_result(include_unsupported=include_unsupported)
    tasks = [
        {
            "task_id": "core-validation",
            "engine_id": "qalc-core",
            "status": "succeeded",
            "config_sha256": "c" * 64,
            "result_sha256": sha256(core),
            "result": core,
        },
        {
            "task_id": "superatom-radial",
            "engine_id": "superatom-ti",
            "status": "succeeded",
            "config_sha256": "d" * 64,
            "result_sha256": sha256(superatom),
            "result": superatom,
        },
    ]
    manifest = {
        "schema": "qalc.experiment",
        "schema_version": 1,
        "experiment": {"id": "ingestion-fixture", "title": "Ingestion fixture"},
        "execution": {"max_workers": 2},
        "tasks": [{"id": "core-validation"}, {"id": "superatom-radial"}],
    }
    return {
        "schema": "qalc.experiment-run-result",
        "schema_version": 1,
        "experiment": manifest["experiment"],
        "status": "succeeded",
        "execution": {"task_count": 2, "succeeded_tasks": 2, "failed_tasks": 0},
        "provenance": {
            "input_sha256": sha256(manifest),
            "input_schema": "qalc.experiment",
            "input_schema_version": 1,
            "task_order": [task["task_id"] for task in tasks],
            "input_manifest": manifest,
        },
        "runtime": {"python_version": "3.x"},
        "tasks": tasks,
        "scientific_scope": {
            "tasks_are_independent": True,
            "physical_coupling_implied": False,
        },
    }


class ExperimentArtifactIngestionTests(unittest.TestCase):
    def test_ingests_both_engines_and_records_unsupported_operations(self):
        source = experiment_result(include_unsupported=True)
        snapshot = copy.deepcopy(source)
        with tempfile.TemporaryDirectory() as directory:
            store = ArtifactStore(directory)
            report = ingest_experiment_artifacts(source, store)

            self.assertEqual(report["schema"], "qalc.experiment-artifact-ingestion")
            self.assertEqual(report["schema_version"], 1)
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["summary"]["task_count"], 2)
            self.assertEqual(report["summary"]["artifact_count"], 6)
            self.assertEqual(report["summary"]["skipped_count"], 1)
            self.assertEqual(report["summary"]["error_count"], 0)
            self.assertEqual(len(store.list()), 6)
            self.assertEqual(store.verify()["status"], "valid")
            self.assertEqual(source, snapshot)

            artifact_types = {entry["artifact_type"] for entry in report["artifacts"]}
            self.assertEqual(
                artifact_types,
                {
                    "qalc.validation-report",
                    "qalc.wavefunction-state",
                    "qalc.hamiltonian.matrix",
                    "qalc.spectrum",
                    "qalc.eigensystem",
                    "superatom.radial-eigensystem",
                },
            )
            superatom_task = next(
                task for task in report["tasks"] if task["engine_id"] == "superatom-ti"
            )
            self.assertEqual(superatom_task["status"], "partial")
            self.assertEqual(
                superatom_task["skipped"][0]["reason"],
                "unsupported_calculation_operation",
            )

    def test_repeated_ingestion_is_content_deduplicated(self):
        source = experiment_result(include_unsupported=False)
        with tempfile.TemporaryDirectory() as directory:
            store = ArtifactStore(directory)
            first = ingest_experiment_artifacts(source, store)
            second = ingest_experiment_artifacts(source, store)
            self.assertEqual(first["source_experiment_sha256"], second["source_experiment_sha256"])
            self.assertEqual(len(store.list()), 6)
            self.assertTrue(all(item["deduplicated"] for item in second["artifacts"]))
            self.assertEqual(store.verify()["status"], "valid")

    def test_cli_ingests_supported_artifacts_from_saved_experiment_result(self):
        source = experiment_result(include_unsupported=False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_path = root / "experiment-result.json"
            store_path = root / "artifact-store"
            output_path = root / "ingestion-report.json"
            source_path.write_text(json.dumps(source), encoding="utf-8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = qalc_cli.main([
                    "experiment", "ingest-artifacts",
                    "--input", str(source_path),
                    "--store", str(store_path),
                    "--output", str(output_path),
                ])
            self.assertEqual(code, 0)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "ingested")
            self.assertEqual(report["summary"]["artifact_count"], 6)
            self.assertEqual(len(ArtifactStore(store_path).list()), 6)

    def test_tampered_experiment_manifest_is_rejected_before_storage(self):
        source = experiment_result()
        source["provenance"]["input_manifest"]["experiment"]["title"] = "Modified"
        with tempfile.TemporaryDirectory() as directory:
            store = ArtifactStore(directory)
            with self.assertRaisesRegex(
                ArtifactIngestionError, "manifest fingerprint does not match"
            ):
                ingest_experiment_artifacts(source, store)
            self.assertEqual(store.list(), [])

    def test_inconsistent_experiment_status_or_counters_are_rejected(self):
        source = experiment_result(include_unsupported=False)
        source["status"] = "partial_failure"
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                ArtifactIngestionError, "overall status does not match"
            ):
                ingest_experiment_artifacts(source, ArtifactStore(directory))
            self.assertEqual(ArtifactStore(directory).list(), [])

        source = experiment_result(include_unsupported=False)
        source["tasks"][0]["status"] = "failed"
        source["tasks"][0].pop("result")
        source["tasks"][0].pop("result_sha256")
        source["tasks"][0]["error"] = {"type": "EngineError", "message": "failed"}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                ArtifactIngestionError, "execution.succeeded_tasks"
            ):
                ingest_experiment_artifacts(source, ArtifactStore(directory))
            self.assertEqual(ArtifactStore(directory).list(), [])

    def test_tampered_task_result_is_recorded_as_source_integrity_failure(self):
        source = experiment_result(include_unsupported=False)
        source["tasks"][0]["result"]["native_result"]["report"]["completed"] = False
        with tempfile.TemporaryDirectory() as directory:
            store = ArtifactStore(directory)
            report = ingest_experiment_artifacts(source, store)
            core = next(task for task in report["tasks"] if task["engine_id"] == "qalc-core")
            self.assertEqual(core["status"], "failed")
            self.assertEqual(core["errors"][0]["stage"], "source_integrity")
            self.assertEqual(report["summary"]["error_count"], 1)
            self.assertEqual(report["status"], "partial")
            self.assertEqual(len(store.list()), 1)

    def test_failed_source_tasks_are_preserved_as_skipped(self):
        source = experiment_result(include_unsupported=False)
        failed = source["tasks"][0]
        failed["status"] = "failed"
        failed.pop("result")
        failed.pop("result_sha256")
        failed["error"] = {"type": "EngineError", "message": "simulated source failure"}
        source["status"] = "partial_failure"
        source["execution"]["succeeded_tasks"] = 1
        source["execution"]["failed_tasks"] = 1
        with tempfile.TemporaryDirectory() as directory:
            report = ingest_experiment_artifacts(source, ArtifactStore(directory))
            self.assertEqual(report["summary"]["skipped_count"], 1)
            core = next(task for task in report["tasks"] if task["task_id"] == "core-validation")
            self.assertEqual(core["status"], "source_task_failed")
            self.assertEqual(core["skipped"][0]["message"], "simulated source failure")

    def test_ingests_typed_furqan_diagnostics_from_a_real_engine_task(self) -> None:
        request = {
            "schema": "qalc.experiment",
            "schema_version": 1,
            "experiment": {"id": "furqan-ingestion", "title": "Furqan diagnostics ingestion"},
            "execution": {"max_workers": 1},
            "tasks": [{
                "id": "furqan-gray-scott",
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
        result = run_experiment(request)
        self.assertEqual(result["status"], "succeeded", result)
        with tempfile.TemporaryDirectory() as directory:
            store = ArtifactStore(directory)
            report = ingest_experiment_artifacts(result, store)
            self.assertEqual(report["status"], "ingested", report)
            self.assertEqual(report["summary"]["artifact_count"], 1)
            self.assertEqual(
                report["artifacts"][0]["artifact_type"],
                "furqan.pde-run-diagnostics",
            )
            self.assertEqual(store.verify()["status"], "valid")

    def test_ingestion_report_schema_matches_python_contract(self):
        schema_path = (
            Path(__file__).resolve().parent
            / "docs" / "schemas"
            / "qalc-experiment-artifact-ingestion-v1.schema.json"
        )
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(
            schema["properties"]["schema"]["const"], INGESTION_SCHEMA
        )
        self.assertEqual(
            schema["properties"]["schema_version"]["const"],
            INGESTION_SCHEMA_VERSION,
        )
        self.assertEqual(
            schema["properties"]["status"]["enum"],
            ["ingested", "partial", "no_artifacts", "failed"],
        )
        self.assertEqual(
            schema["$defs"]["artifactRef"]["properties"]["artifact_type"]["enum"],
            list(ARTIFACT_TYPES),
        )

    @unittest.skipUnless(
        superatom_dependencies_available(),
        "install qalc[superatom] for real-engine experiment ingestion",
    )
    def test_real_concurrent_experiment_can_be_ingested_end_to_end(self):
        request = {
            "schema": "qalc.experiment",
            "schema_version": 1,
            "experiment": {
                "id": "real-ingestion-check",
                "title": "End-to-end experiment ingestion regression",
            },
            "execution": {"max_workers": 2},
            "tasks": [
                {
                    "id": "core-validation",
                    "engine": "qalc-core",
                    "config": {
                        "model": "periodic_chain",
                        "n_sites": 8,
                        "steps": 3,
                        "dt": 0.02,
                    },
                },
                {
                    "id": "superatom-radial",
                    "engine": "superatom-ti",
                    "config": {
                        "schema_version": 1,
                        "study": {"title": "Real ingestion regression"},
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
                            "id": "radial-real-ingest",
                            "operation": "fd_eigensystem",
                            "parameters": {
                                "j": 0.5,
                                "parity": 1,
                                "radius": 1.5968885466001494,
                                "energy_min": -0.3,
                                "energy_max": 0.3,
                                "n": 80,
                                "max_states": 8,
                            },
                        }],
                    },
                },
            ],
        }
        result = run_experiment(request)
        self.assertEqual(result["status"], "succeeded")
        with tempfile.TemporaryDirectory() as directory:
            store = ArtifactStore(directory)
            report = ingest_experiment_artifacts(result, store)
            self.assertEqual(report["status"], "ingested")
            self.assertEqual(report["summary"]["artifact_count"], 6)
            self.assertEqual(store.verify()["status"], "valid")
            self.assertEqual(
                {entry["artifact_type"] for entry in report["artifacts"]},
                {
                    "qalc.validation-report",
                    "qalc.wavefunction-state",
                    "qalc.hamiltonian.matrix",
                    "qalc.spectrum",
                    "qalc.eigensystem",
                    "superatom.radial-eigensystem",
                },
            )


if __name__ == "__main__":
    unittest.main()
