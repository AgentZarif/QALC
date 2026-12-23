"""Regression tests for the QALC-integrated Furqan engine."""

from __future__ import annotations

import json
import threading
import time
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from main_api import app
from qalc_engines import (
    EngineError, get_engine_info, list_engines, run_engine,
    run_experiment, run_research_workflow,
)
from qalc_engines.runner import run_engine_in_workflow
from qalc_engines.furqan_adapter import validate_furqan_configuration


CLIENT = TestClient(app)


def navier_stokes_config() -> dict:
    return {
        "solver_name": "navier_stokes",
        "params": {"nx": 16, "ny": 16, "nu": 0.01},
        "total_time": 0.002,
        "target_dt": 0.001,
        "max_steps": 10,
    }


def gray_scott_config() -> dict:
    return {
        "solver_name": "reaction_diffusion",
        "params": {"nx": 16, "ny": 16},
        "total_time": 0.001,
        "target_dt": 0.0001,
        "max_steps": 100,
    }


class FurqanRegistryTests(unittest.TestCase):
    def test_registry_exposes_three_separate_engines(self) -> None:
        identifiers = {item["id"] for item in list_engines()}
        self.assertEqual(identifiers, {"qalc-core", "furqan", "superatom-ti"})
        info = get_engine_info("furqan")
        self.assertEqual(info["upstream_version"], "1.2.0")
        self.assertIn("navier", info["scientific_scope"].lower())
        self.assertTrue(info["runtime"]["available"])
        self.assertEqual(info["runtime"]["resource_policy"]["max_concurrent_runs"], 1)

    def test_furqan_alias_resolves(self) -> None:
        self.assertEqual(get_engine_info("furqan-universal")["id"], "furqan")


class FurqanAdapterTests(unittest.TestCase):
    def test_navier_stokes_run_preserves_native_report_and_provenance(self) -> None:
        result = run_engine("furqan", navier_stokes_config())
        self.assertEqual(result["schema"], "qalc.engine-run-result")
        self.assertEqual(result["execution_status"], "succeeded")
        self.assertIsNone(result["halted_reason"])
        self.assertEqual(result["engine"]["id"], "furqan")
        self.assertEqual(result["engine"]["version"], "1.2.0")
        self.assertEqual(result["native_result"]["schema"], "furqan.experiment-report")
        report = result["native_result"]["report"]
        self.assertEqual(report["solver_name"], "navier_stokes")
        self.assertTrue(report["completed"], report["halted_reason"])
        self.assertGreater(report["n_steps"], 0)
        self.assertTrue(result["interpretation"]["native_report_preserved"])
        self.assertFalse(result["interpretation"]["numerical_results_automatically_certified"])
        self.assertEqual(len(result["provenance"]["configuration_sha256"]), 64)
        json.dumps(result, allow_nan=False)

    def test_gray_scott_run_uses_same_engine_envelope(self) -> None:
        result = run_engine("furqan", gray_scott_config())
        self.assertEqual(result["engine"]["id"], "furqan")
        self.assertEqual(result["execution_status"], "succeeded")
        report = result["native_result"]["report"]
        self.assertEqual(report["solver_name"], "reaction_diffusion")
        self.assertTrue(report["completed"], report["halted_reason"])
        self.assertGreater(report["n_steps"], 0)
        json.dumps(result, allow_nan=False)

    def test_invalid_fields_and_nonfinite_values_fail_closed(self) -> None:
        bad = navier_stokes_config()
        bad["unexpected"] = True
        with self.assertRaises(EngineError):
            validate_furqan_configuration(bad)

        bad = navier_stokes_config()
        bad["total_time"] = float("nan")
        with self.assertRaises(EngineError):
            validate_furqan_configuration(bad)

        bad = navier_stokes_config()
        bad["params"]["nx"] = True
        with self.assertRaises(EngineError):
            validate_furqan_configuration(bad)

        bad = navier_stokes_config()
        bad["solver_name"] = "not-a-solver"
        with self.assertRaises(EngineError):
            validate_furqan_configuration(bad)

        with self.assertRaises(EngineError):
            validate_furqan_configuration({1: "not a JSON key"})

        bad = navier_stokes_config()
        bad["params"] = {1: 0.01}
        with self.assertRaises(EngineError):
            validate_furqan_configuration(bad)


        bad = navier_stokes_config()
        bad["total_time"] = 10**1000
        with self.assertRaisesRegex(EngineError, "finite JSON number"):
            validate_furqan_configuration(bad)

    def test_cell_step_budget_rejects_pathological_request(self) -> None:
        bad = {
            "solver_name": "navier_stokes",
            "params": {"nx": 512, "ny": 512},
            "total_time": 1.0,
            "target_dt": 0.001,
            "max_steps": 2000,
        }
        with self.assertRaises(EngineError):
            validate_furqan_configuration(bad)

    def test_halted_native_report_is_explicit_in_engine_envelope(self) -> None:
        halted_report = {
            "completed": False,
            "halted_reason": "step budget exhausted",
            "n_steps": 1,
        }
        with mock.patch(
            "qalc_engines.furqan.engine.FurqanOrchestrator.run_experiment"
        ) as run:
            run.return_value.to_dict.return_value = halted_report
            result = run_engine("furqan", navier_stokes_config())
        self.assertEqual(result["execution_status"], "halted")
        self.assertEqual(result["halted_reason"], "step budget exhausted")
        self.assertEqual(result["native_result"]["report"], halted_report)

    def test_parallel_furqan_run_is_rejected_while_engine_is_busy(self) -> None:
        from qalc_engines import furqan_adapter

        self.assertTrue(furqan_adapter._FURQAN_EXECUTION_LOCK.acquire(blocking=False))
        try:
            with self.assertRaisesRegex(EngineError, "already running"):
                run_engine("furqan", navier_stokes_config())
        finally:
            furqan_adapter._FURQAN_EXECUTION_LOCK.release()

    def test_unexpected_native_solver_exception_is_contained(self) -> None:
        with mock.patch(
            "qalc_engines.furqan.engine.FurqanOrchestrator.run_experiment",
            side_effect=RuntimeError("internal native failure detail"),
        ):
            with self.assertRaisesRegex(EngineError, "RuntimeError") as caught:
                run_engine("furqan", navier_stokes_config())
        self.assertNotIn("internal native failure detail", str(caught.exception))


class FurqanWorkflowConcurrencyTests(unittest.TestCase):
    def _assert_workflow_serializes_furqan(self, execute_workflow) -> None:
        active_runs = 0
        maximum_active_runs = 0
        guard = threading.Lock()

        class NativeReport:
            def __init__(self, solver_name: str):
                self.solver_name = solver_name

            def to_dict(self) -> dict:
                return {
                    "solver_name": self.solver_name,
                    "completed": True,
                    "halted_reason": None,
                    "final_time": 0.001,
                    "n_steps": 1,
                    "final_state_summary": {"u": 1.0, "v": 1.0},
                    "final_state_min_summary": {"u": 0.0, "v": 0.0},
                    "verification": {
                        "is_valid": True,
                        "max_residual": 0.0,
                        "laws_checked": ["mass_conservation"],
                        "details": [],
                    },
                    "verification_history_min_residual": 0.0,
                    "verification_history_max_residual": 0.0,
                    "analytic_error": None,
                    "stability_log": [{
                        "time": 0.001,
                        "dt": 0.001,
                        "max_velocity": 0.0,
                        "cfl_limit_dt": None,
                        "action": "accept",
                    }],
                }

        def fake_native_run(*args, **kwargs):
            nonlocal active_runs, maximum_active_runs
            with guard:
                active_runs += 1
                maximum_active_runs = max(maximum_active_runs, active_runs)
            try:
                # Keep the first native run active while the other task reaches
                # the scheduler, making an accidental concurrent submission
                # deterministic rather than timing-dependent.
                time.sleep(0.04)
                return NativeReport(kwargs['solver_name'])
            finally:
                with guard:
                    active_runs -= 1

        with mock.patch(
            "qalc_engines.furqan.engine.FurqanOrchestrator.run_experiment",
            side_effect=fake_native_run,
        ):
            result = execute_workflow()

        self.assertEqual(result["status"], "succeeded", result)
        self.assertEqual(
            [task["status"] for task in result["tasks"]],
            ["succeeded", "succeeded"],
        )
        self.assertEqual(maximum_active_runs, 1)
        for task in result["tasks"]:
            if task.get("kind") == "engine":
                self.assertEqual(
                    [item["artifact_type"] for item in task["artifacts"]],
                    ["furqan.pde-run-diagnostics"],
                )

    def test_independent_experiment_serializes_multiple_furqan_tasks(self) -> None:
        tasks = [
            {"id": "furqan-one", "engine": "furqan", "config": navier_stokes_config()},
            {"id": "furqan-two", "engine": "furqan", "config": gray_scott_config()},
        ]

        def execute():
            return run_experiment({
                "schema": "qalc.experiment",
                "schema_version": 1,
                "experiment": {"id": "furqan-serial", "title": "Serialized Furqan run"},
                "execution": {"max_workers": 2},
                "tasks": tasks,
            })

        self._assert_workflow_serializes_furqan(execute)

    def test_workflow_dispatch_waits_for_direct_furqan_slot(self) -> None:
        from qalc_engines import furqan_adapter

        class NativeReport:
            def __init__(self, solver_name: str):
                self.solver_name = solver_name

            def to_dict(self) -> dict:
                return {
                    "solver_name": self.solver_name,
                    "completed": True,
                    "halted_reason": None,
                    "final_time": 0.001,
                    "n_steps": 1,
                    "final_state_summary": {"u": 1.0, "v": 1.0},
                    "final_state_min_summary": {"u": 0.0, "v": 0.0},
                    "verification": {
                        "is_valid": True,
                        "max_residual": 0.0,
                        "laws_checked": ["mass_conservation"],
                        "details": [],
                    },
                    "verification_history_min_residual": 0.0,
                    "verification_history_max_residual": 0.0,
                    "analytic_error": None,
                    "stability_log": [{
                        "time": 0.001,
                        "dt": 0.001,
                        "max_velocity": 0.0,
                        "cfl_limit_dt": None,
                        "action": "accept",
                    }],
                }

        entered = threading.Event()
        finished = threading.Event()
        failure = []

        def fake_native_run(*args, **kwargs):
            entered.set()
            return NativeReport(kwargs['solver_name'])

        self.assertTrue(furqan_adapter._FURQAN_EXECUTION_LOCK.acquire(blocking=False))
        try:
            def workflow_call():
                try:
                    with mock.patch(
                        "qalc_engines.furqan.engine.FurqanOrchestrator.run_experiment",
                        side_effect=fake_native_run,
                    ):
                        run_engine_in_workflow("furqan", navier_stokes_config())
                except Exception as exc:
                    failure.append(exc)
                finally:
                    finished.set()

            thread = threading.Thread(target=workflow_call)
            thread.start()
            self.assertFalse(finished.wait(timeout=0.05))
        finally:
            furqan_adapter._FURQAN_EXECUTION_LOCK.release()
        thread.join(timeout=3.0)
        self.assertFalse(thread.is_alive(), "workflow dispatch did not leave the Furqan queue")
        self.assertTrue(entered.is_set())
        self.assertTrue(finished.is_set())
        self.assertEqual(failure, [])

    def test_dependency_dag_serializes_multiple_furqan_tasks(self) -> None:
        tasks = [
            {"id": "furqan-one", "kind": "engine", "engine": "furqan", "config": navier_stokes_config()},
            {"id": "furqan-two", "kind": "engine", "engine": "furqan", "config": gray_scott_config()},
        ]

        def execute():
            return run_research_workflow({
                "schema": "qalc.workflow",
                "schema_version": 1,
                "workflow": {"id": "furqan-dag", "title": "Serialized Furqan DAG"},
                "execution": {"max_workers": 2},
                "tasks": tasks,
            })

        self._assert_workflow_serializes_furqan(execute)


class FurqanAPITests(unittest.TestCase):
    def test_catalog_and_execution_api(self) -> None:
        catalog = CLIENT.get("/engines")
        self.assertEqual(catalog.status_code, 200, catalog.text)
        self.assertIn("furqan", {item["id"] for item in catalog.json()["engines"]})

        response = CLIENT.post("/engines/furqan/run", json=navier_stokes_config())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["engine"]["id"], "furqan")
        self.assertTrue(response.json()["native_result"]["report"]["completed"])

    def test_api_rejects_malformed_furqan_request(self) -> None:
        bad = navier_stokes_config()
        bad["extra_field"] = "reject me"
        response = CLIENT.post("/engines/furqan/run", json=bad)
        self.assertEqual(response.status_code, 422, response.text)


if __name__ == "__main__":
    unittest.main()
