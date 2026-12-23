"""Regression tests for the QALC multi-engine contract and Superatom adapter."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
from unittest import mock
from pathlib import Path

import qalc_cli
from fastapi.testclient import TestClient
from main_api import app
from qalc_engines import (
    EngineError,
    get_engine_info,
    list_engines,
    run_engine,
    run_experiment,
    superatom_dependencies_available,
    superatom_dependency_status,
    validate_superatom_workload,
)
from qalc_engines.superatom_ti.workflow import execute_config


API_CLIENT = TestClient(app)


def _config() -> dict:
    return {
        "schema_version": 1,
        "study": {"title": "QALC-Superatom adapter smoke test"},
        "model": {
            "A": 1.0,
            "B": 1.0,
            "M": 4.75,
            "units": {"energy": "eV", "length": "nm", "convention": "hbar=1"},
        },
        "calculations": [
            {
                "id": "residual-smoke",
                "operation": "residual",
                "parameters": {
                    "energy": 0.0,
                    "j": 0.5,
                    "parity": 1,
                    "radius": 1.5,
                },
            }
        ],
    }


def _experiment_config() -> dict:
    return {
        "schema": "qalc.experiment",
        "schema_version": 1,
        "experiment": {
            "id": "qalc-superatom-joint-smoke",
            "title": "QALC Core, Furqan, and Superatom parallel smoke study",
            "tags": ["integration", "parallel"],
        },
        "execution": {"max_workers": 3},
        "tasks": [
            {
                "id": "core-chain",
                "engine": "qalc-core",
                "config": {"model": "periodic_chain", "n_sites": 8, "steps": 3, "dt": 0.02},
            },
            {
                "id": "superatom-residual",
                "engine": "superatom-ti",
                "config": _config(),
            },
            {
                "id": "furqan-gray-scott",
                "engine": "furqan",
                "config": {
                    "solver_name": "reaction_diffusion",
                    "params": {"nx": 16, "ny": 16},
                    "total_time": 0.001,
                    "target_dt": 0.0001,
                    "max_steps": 100,
                },
            },
        ],
    }


class MultiEngineAPITests(unittest.TestCase):
    def test_api_lists_and_describes_all_engines(self) -> None:
        response = API_CLIENT.get("/engines")
        self.assertEqual(response.status_code, 200, response.text)
        identifiers = {item["id"] for item in response.json()["engines"]}
        self.assertEqual(identifiers, {"qalc-core", "furqan", "superatom-ti"})

        detail = API_CLIENT.get("/engines/qalc-core")
        self.assertEqual(detail.status_code, 200, detail.text)
        self.assertTrue(detail.json()["common_engine_run"])

    def test_api_runs_qalc_core_through_common_envelope(self) -> None:
        response = API_CLIENT.post(
            "/engines/qalc-core/run",
            json={"model": "periodic_chain", "n_sites": 8, "steps": 3, "dt": 0.02},
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["schema"], "qalc.engine-run-result")
        self.assertEqual(result["engine"]["id"], "qalc-core")
        self.assertTrue(result["native_result"]["report"]["completed"])

    def test_api_handles_superatom_engine_and_optional_dependency_floor(self) -> None:
        response = API_CLIENT.post("/engines/superatom-ti/run", json=_config())
        if superatom_dependencies_available():
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            self.assertEqual(result["engine"]["id"], "superatom-ti")
            self.assertEqual(result["native_result"]["schema"], "superatom.run-results")
        else:
            self.assertEqual(response.status_code, 422, response.text)
            self.assertIn("qalc[superatom]", response.json()["detail"]["reason"])

    @unittest.skipUnless(
        superatom_dependencies_available(),
        "install qalc[superatom] to exercise both engines through the experiment API",
    )
    def test_api_runs_all_engines_as_one_experiment(self) -> None:
        response = API_CLIENT.post("/experiments/run", json=_experiment_config())
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        self.assertEqual(report["schema"], "qalc.experiment-run-result")
        self.assertEqual(report["status"], "succeeded")
        self.assertEqual(report["execution"]["task_count"], 3)
        self.assertEqual(
            [task["engine_id"] for task in report["tasks"]],
            ["qalc-core", "superatom-ti", "furqan"],
        )
        self.assertEqual(
            report["tasks"][0]["result"]["native_result"]["schema"],
            "qalc-core.simulation-result",
        )
        self.assertEqual(
            report["tasks"][1]["result"]["native_result"]["schema"],
            "superatom.run-results",
        )
        self.assertEqual(
            report["tasks"][2]["result"]["native_result"]["schema"],
            "furqan.experiment-report",
        )

    def test_api_rejects_unknown_engine_and_invalid_core_request(self) -> None:
        unknown = API_CLIENT.get("/engines/not-an-engine")
        self.assertEqual(unknown.status_code, 404)
        invalid = API_CLIENT.post("/engines/qalc-core/run", json={"model": "invalid"})
        self.assertEqual(invalid.status_code, 422)


class SuperatomResourcePolicyTests(unittest.TestCase):
    def test_dimensionless_model_parameter_and_angular_momentum_are_bounded(self) -> None:
        extreme = _config()
        extreme["model"] = {
            "A": 1.0e-308,
            "B": 1.0e308,
            "M": 1.0e308,
            "units": {"energy": "eV", "length": "nm"},
        }
        with self.assertRaisesRegex(EngineError, "dimensionless parameter"):
            validate_superatom_workload(extreme)

        high_j = _config()
        high_j["calculations"][0]["parameters"]["j"] = 1000.5
        with self.assertRaisesRegex(EngineError, "parameters.j"):
            validate_superatom_workload(high_j)

    def test_default_superatom_workload_is_within_the_published_policy(self) -> None:
        from qalc_engines import superatom_resource_policy

        estimate = validate_superatom_workload(_config())
        self.assertEqual(estimate["calculation_count"], 1)
        self.assertLessEqual(
            estimate["estimated_work_units"],
            superatom_resource_policy()["max_total_work_units"],
        )

    def test_adapter_rejects_oversized_workload_before_importing_solver(self) -> None:
        from qalc_engines import run_engine

        request = _config()
        request["calculations"][0] = {
            "id": "too-large",
            "operation": "fd_spectrum",
            "parameters": {
                "j": 0.5, "parity": 1, "radius": 1.5,
                "energy_min": -0.3, "energy_max": 0.3, "n": 1501,
            },
        }
        with mock.patch("qalc_engines.superatom_ti.workflow.execute_config") as execute:
            with self.assertRaisesRegex(EngineError, "parameters.n"):
                run_engine("superatom-ti", request)
        execute.assert_not_called()

    def test_oversized_integer_parameter_vectors_fail_before_recursive_json_walk(self) -> None:
        from qalc_engines import run_engine

        request = _config()
        request["calculations"][0] = {
            "id": "convergence",
            "operation": "convergence",
            "parameters": {
                "j": 0.5, "parity": 1, "radius": 1.5,
                "energy_min": -0.3, "energy_max": 0.3,
                "grid_sizes": [20, 40, 80, 160, 320],
            },
        }
        with self.assertRaisesRegex(EngineError, "four-item work-policy cap"):
            run_engine("superatom-ti", request)

    def test_adapter_operation_schema_matches_upstream_workflow(self) -> None:
        from qalc_engines.superatom_adapter import _OPERATION_PARAMETERS as adapter_operations
        from qalc_engines.superatom_ti.workflow import _OPERATION_PARAMETERS as upstream_operations

        self.assertEqual(adapter_operations, upstream_operations)

    def test_full_upstream_schema_shape_is_rejected_before_dependency_probe(self) -> None:
        from qalc_engines import run_engine

        malformed = []

        missing_id = _config()
        del missing_id["calculations"][0]["id"]
        malformed.append((missing_id, "missing required fields"))

        unknown_parameter = _config()
        unknown_parameter["calculations"][0]["parameters"]["unexpected"] = 1
        malformed.append((unknown_parameter, "unsupported fields"))

        missing_parameter = _config()
        del missing_parameter["calculations"][0]["parameters"]["energy"]
        malformed.append((missing_parameter, "missing required fields"))

        invalid_version = _config()
        invalid_version["schema_version"] = True
        malformed.append((invalid_version, "schema_version"))

        unknown_root = _config()
        unknown_root["extra"] = True
        malformed.append((unknown_root, "unsupported fields"))

        for request, message in malformed:
            with self.subTest(message=message):
                with mock.patch(
                    "qalc_engines.superatom_adapter.superatom_dependency_status"
                ) as dependency_status:
                    with self.assertRaisesRegex(EngineError, message):
                        run_engine("superatom-ti", request)
                dependency_status.assert_not_called()

    def test_unhashable_strategy_value_fails_with_engine_error(self) -> None:
        request = _config()
        request["calculations"][0] = {
            "id": "scan",
            "operation": "zero_modes",
            "parameters": {
                "j": 0.5, "parity": 1,
                "radius_min": 1.0, "radius_max": 2.0,
                "strategy": ["adaptive"],
            },
        }
        with self.assertRaisesRegex(EngineError, "strategy must be one of"):
            validate_superatom_workload(request)

    def test_malformed_calculation_shape_fails_before_runtime_dependency_check(self) -> None:
        from qalc_engines import run_engine

        malformed_requests = []
        bad_operation = _config()
        bad_operation["calculations"][0]["operation"] = {"unexpected": "object"}
        malformed_requests.append((bad_operation, "operation must be one of"))

        bad_parameters = _config()
        bad_parameters["calculations"][0]["parameters"] = None
        malformed_requests.append((bad_parameters, "parameters must be a JSON object"))

        for request, message in malformed_requests:
            with self.subTest(message=message):
                with mock.patch(
                    "qalc_engines.superatom_adapter.superatom_dependency_status"
                ) as dependency_status:
                    with self.assertRaisesRegex(EngineError, message):
                        run_engine("superatom-ti", request)
                dependency_status.assert_not_called()

    def test_python_only_values_and_non_string_keys_are_rejected_at_adapter_boundary(self) -> None:
        request = _config()
        request["calculations"][0]["model_overrides"] = {1: 2.0}
        with self.assertRaisesRegex(EngineError, "object keys must be strings"):
            validate_superatom_workload(request)

        request = _config()
        request["calculations"][0]["parameters"]["extension"] = (1, 2)
        with self.assertRaisesRegex(EngineError, "non-JSON value"):
            validate_superatom_workload(request)

    def test_unknown_model_override_is_rejected_at_adapter_boundary(self) -> None:
        request = _config()
        request["calculations"][0]["model_overrides"] = {"unknown": 1.0}
        with self.assertRaisesRegex(EngineError, "unsupported fields"):
            validate_superatom_workload(request)

    def test_invalid_model_override_shape_fails_at_adapter_boundary(self) -> None:
        request = _config()
        request["calculations"][0]["model_overrides"] = ["not", "an", "object"]
        with self.assertRaisesRegex(EngineError, "model_overrides must be a JSON object"):
            validate_superatom_workload(request)
    def test_calculation_count_and_individual_grid_limits_fail_before_execution(self) -> None:
        too_many = _config()
        too_many["calculations"] = too_many["calculations"] * 9
        with self.assertRaisesRegex(EngineError, "maximum of 8 calculations"):
            validate_superatom_workload(too_many)

        large_grid = _config()
        large_grid["calculations"][0] = {
            "id": "oversized-fd",
            "operation": "fd_spectrum",
            "parameters": {
                "j": 0.5, "parity": 1, "radius": 1.5,
                "energy_min": -0.3, "energy_max": 0.3, "n": 1501,
            },
        }
        with self.assertRaisesRegex(EngineError, "parameters.n"):
            validate_superatom_workload(large_grid)

    def test_stability_and_contour_vector_sizes_are_bounded(self) -> None:
        stability = _config()
        stability["calculations"][0] = {
            "id": "stability",
            "operation": "stability",
            "parameters": {
                "j": 0.5, "parity": 1, "scan_variable": "radius",
                "lower": 1.0, "upper": 2.0, "samples": 626,
            },
        }
        with self.assertRaisesRegex(EngineError, "samples"):
            validate_superatom_workload(stability)

        contour = _config()
        contour["calculations"][0] = {
            "id": "contour",
            "operation": "contour_count",
            "parameters": {
                "j": 0.5, "parity": 1, "radius": 1.5,
                "energy_min": -0.3, "energy_max": 0.3,
                "contour_resolutions": [32, 64, 128, 256, 512],
            },
        }
        with self.assertRaisesRegex(EngineError, "contour_resolutions"):
            validate_superatom_workload(contour)

    def test_aggregate_superatom_work_budget_rejects_multiple_large_eigensystems(self) -> None:
        config = _config()
        config["calculations"] = [
            {
                "id": f"fd-{index}",
                "operation": "fd_eigensystem",
                "parameters": {
                    "j": 0.5, "parity": 1, "radius": 1.5,
                    "energy_min": -0.3, "energy_max": 0.3,
                    "n": 1200, "max_states": 32,
                },
            }
            for index in range(3)
        ]
        with self.assertRaisesRegex(EngineError, "aggregate work budget"):
            validate_superatom_workload(config)


class SuperatomDependencyRangeTests(unittest.TestCase):
    def test_declared_upper_dependency_bounds_are_enforced(self) -> None:
        with mock.patch("numpy.__version__", "3.0.0"), mock.patch("scipy.__version__", "1.11.0"):
            status = superatom_dependency_status()
        self.assertFalse(status["available"])
        self.assertIn("numpy>=1.26,<3", status["missing_requirements"])

        with mock.patch("numpy.__version__", "1.26.0"), mock.patch("scipy.__version__", "2.0.0"):
            status = superatom_dependency_status()
        self.assertFalse(status["available"])
        self.assertIn("scipy>=1.11,<2", status["missing_requirements"])

    def test_prerelease_dependencies_are_not_accepted_as_final_releases(self) -> None:
        with mock.patch("numpy.__version__", "2.1.0rc1"), mock.patch("scipy.__version__", "1.14.0"):
            numpy_status = superatom_dependency_status()
        self.assertFalse(numpy_status["available"])
        self.assertIn("numpy>=1.26,<3", numpy_status["missing_requirements"])

        with mock.patch("numpy.__version__", "2.2.0"), mock.patch("scipy.__version__", "1.15.0.dev1"):
            scipy_status = superatom_dependency_status()
        self.assertFalse(scipy_status["available"])
        self.assertIn("scipy>=1.11,<2", scipy_status["missing_requirements"])

    def test_supported_dependency_interval_is_accepted(self) -> None:
        with mock.patch("numpy.__version__", "2.2.0"), mock.patch("scipy.__version__", "1.14.0"):
            status = superatom_dependency_status()
        self.assertTrue(status["available"])
        self.assertEqual(status["missing_requirements"], [])


class QALCCoreAdapterValidationTests(unittest.TestCase):
    def test_numeric_fields_reject_boolean_and_string_coercion(self) -> None:
        from qalc_engines import run_engine

        cases = [
            ({"model": "periodic_chain", "steps": True}, "steps must be a JSON integer"),
            ({"model": "periodic_chain", "n_sites": False}, "n_sites must be a JSON integer"),
            ({"model": "periodic_chain", "dt": "0.01"}, "dt must be a JSON number"),
            ({"model": "periodic_chain", "hopping_eV": True}, "hopping_eV must be a JSON number"),
            ({"model": "periodic_chain", "initial_state_real": [True], "initial_state_imag": [0.0]}, "initial_state_real must be an array"),
        ]
        for request, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(EngineError, message):
                    run_engine("qalc-core", request)

    def test_unexpected_native_exception_is_contained_without_leaking_details(self) -> None:
        from qalc_engines import run_engine

        with mock.patch(
            "main_api.simulate",
            side_effect=RuntimeError("internal native implementation detail"),
        ):
            with self.assertRaisesRegex(EngineError, "RuntimeError") as caught:
                run_engine("qalc-core", {"model": "periodic_chain"})
        self.assertNotIn("internal native implementation detail", str(caught.exception))

    def test_python_only_mapping_shapes_are_rejected_before_pydantic(self) -> None:
        from qalc_engines import run_engine

        with self.assertRaisesRegex(EngineError, "object keys must be strings"):
            run_engine("qalc-core", {1: "not a JSON key"})
        with self.assertRaisesRegex(EngineError, "non-JSON value"):
            run_engine("qalc-core", {"model": "periodic_chain", "extension": (1, 2)})


class EngineRegistryTests(unittest.TestCase):
    def test_registry_exposes_all_engines(self) -> None:
        engines = list_engines()
        identifiers = {engine["id"] for engine in engines}
        self.assertEqual(identifiers, {"qalc-core", "furqan", "superatom-ti"})

    def test_superatom_metadata_declares_physics_scope_and_operations(self) -> None:
        info = get_engine_info("superatom")
        self.assertEqual(info["id"], "superatom-ti")
        self.assertEqual(info["upstream_version"], "0.14.0")
        self.assertIn("fd_eigensystem", info["operations"])
        self.assertIn("not", info["scientific_scope"])
        self.assertIn("runtime", info)
        self.assertEqual(
            info["runtime"]["available"],
            superatom_dependencies_available(),
        )
        self.assertIn("resource_policy", info["runtime"])
        self.assertEqual(info["runtime"]["resource_policy"]["max_calculations"], 8)

    def test_unknown_engine_is_rejected(self) -> None:
        with self.assertRaises(EngineError):
            get_engine_info("not-a-real-engine")

    def test_qalc_core_uses_native_simulation_inside_common_envelope(self) -> None:
        config = {"model": "periodic_chain", "n_sites": 8, "steps": 3, "dt": 0.02}
        info = get_engine_info("qalc-core")
        self.assertTrue(info["common_engine_run"])
        result = run_engine("qalc-core", config)
        self.assertEqual(result["schema"], "qalc.engine-run-result")
        self.assertEqual(result["engine"]["id"], "qalc-core")
        self.assertEqual(result["native_result"]["schema"], "qalc-core.simulation-result")
        self.assertTrue(result["native_result"]["report"]["completed"])
        self.assertEqual(result["provenance"]["input_configuration"]["model"], "periodic_chain")
        json.dumps(result, allow_nan=False)

    def test_qalc_core_rejects_invalid_simulation_configuration(self) -> None:
        with self.assertRaises(EngineError):
            run_engine("qalc-core", {"model": "not-a-qalc-model"})


class SuperatomEngineAdapterTests(unittest.TestCase):
    @unittest.skipUnless(
        superatom_dependencies_available(),
        "install qalc[superatom] to run the vendored Superatom numerical engine",
    )
    def test_common_result_preserves_native_superatom_report(self) -> None:
        native = execute_config(_config())
        wrapped = run_engine("superatom-ti", _config())

        self.assertEqual(wrapped["schema"], "qalc.engine-run-result")
        self.assertEqual(wrapped["schema_version"], 1)
        self.assertEqual(wrapped["engine"]["id"], "superatom-ti")
        self.assertEqual(wrapped["engine"]["version"], "0.14.0")
        self.assertEqual(wrapped["native_result"]["schema"], "superatom.run-results")
        self.assertEqual(wrapped["native_result"]["schema_version"], 1)
        preserved = wrapped["native_result"]["report"]
        self.assertEqual(preserved["calculations"], native["calculations"])
        self.assertEqual(
            preserved["provenance"]["config_sha256"],
            native["provenance"]["config_sha256"],
        )
        self.assertEqual(
            wrapped["provenance"]["configuration_sha256"],
            native["provenance"]["config_sha256"],
        )
        self.assertTrue(wrapped["interpretation"]["native_report_preserved"])
        self.assertFalse(wrapped["interpretation"]["automatic_unit_conversion_performed"])
        json.dumps(wrapped, allow_nan=False)

    @unittest.skipUnless(
        superatom_dependencies_available(),
        "install qalc[superatom] to run the vendored Superatom numerical engine",
    )
    def test_engine_rejects_invalid_native_configuration(self) -> None:
        with self.assertRaises(ValueError):
            run_engine("superatom-ti", {"schema_version": 1})

    @unittest.skipUnless(
        not superatom_dependencies_available(),
        "this regression is specific to the dependency-light QALC installation",
    )
    def test_missing_optional_dependencies_produce_install_hint(self) -> None:
        with self.assertRaisesRegex(EngineError, r"qalc\[superatom\]"):
            run_engine("superatom-ti", _config())


class SuperatomUnifiedCLITests(unittest.TestCase):
    def test_engine_run_qalc_core_uses_common_result_envelope(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "core.json"
            output_path = root / "results" / "core.json"
            config_path.write_text(
                json.dumps({"model": "periodic_chain", "n_sites": 8, "steps": 3, "dt": 0.02}),
                encoding="utf-8",
            )
            code = qalc_cli.main([
                "engine", "run", "qalc-core",
                "--config", str(config_path),
                "--output", str(output_path),
            ])
            self.assertEqual(code, 0)
            result = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(result["schema"], "qalc.engine-run-result")
            self.assertEqual(result["engine"]["id"], "qalc-core")
            self.assertTrue(result["native_result"]["report"]["completed"])

    def test_engines_json_command(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = qalc_cli.main(["engines", "--json"])
        self.assertEqual(code, 0)
        identifiers = {item["id"] for item in json.loads(output.getvalue())}
        self.assertEqual(identifiers, {"qalc-core", "furqan", "superatom-ti"})

    def test_engine_info_json_command(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = qalc_cli.main(["engine", "info", "superatom-ti", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["id"], "superatom-ti")

    @unittest.skipUnless(
        superatom_dependencies_available(),
        "install qalc[superatom] to exercise qalc engine run",
    )
    def test_engine_run_writes_versioned_qalc_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "study.json"
            output_path = root / "results" / "run.json"
            config_path.write_text(json.dumps(_config()), encoding="utf-8")
            code = qalc_cli.main([
                "engine", "run", "superatom-ti",
                "--config", str(config_path),
                "--output", str(output_path),
            ])
            self.assertEqual(code, 0)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], "qalc.engine-run-result")
            self.assertEqual(payload["native_result"]["schema"], "superatom.run-results")


class ExperimentSchemaContractTests(unittest.TestCase):
    def test_versioned_json_schemas_match_the_runnable_example(self) -> None:
        root = Path(__file__).resolve().parent
        input_schema = json.loads(
            (root / "docs" / "schemas" / "qalc-experiment-v1.schema.json").read_text(encoding="utf-8")
        )
        result_schema = json.loads(
            (root / "docs" / "schemas" / "qalc-experiment-run-result-v1.schema.json").read_text(encoding="utf-8")
        )
        example = json.loads(
            (root / "examples" / "multi_engine_experiment.json").read_text(encoding="utf-8")
        )
        self.assertEqual(input_schema["properties"]["schema"]["const"], "qalc.experiment")
        self.assertEqual(input_schema["properties"]["schema_version"]["const"], 1)
        self.assertEqual(result_schema["properties"]["schema"]["const"], "qalc.experiment-run-result")
        self.assertEqual(result_schema["properties"]["schema_version"]["const"], 1)
        self.assertEqual(example["schema"], input_schema["properties"]["schema"]["const"])
        self.assertEqual(example["schema_version"], input_schema["properties"]["schema_version"]["const"])
        self.assertIn("sweep", input_schema["properties"]["tasks"]["items"]["properties"])
        supported = set(input_schema["properties"]["tasks"]["items"]["properties"]["engine"]["enum"])
        self.assertEqual({task["engine"] for task in example["tasks"]}, supported)
        self.assertFalse(input_schema["additionalProperties"])
        self.assertFalse(result_schema["additionalProperties"])
        result_task_variants = result_schema["properties"]["tasks"]["items"]["oneOf"]
        for variant in result_task_variants:
            self.assertIn("furqan", variant["properties"]["engine_id"]["enum"])
        failed_variant = next(
            variant for variant in result_task_variants
            if variant["properties"]["status"]["const"] == "failed"
        )
        self.assertIn("result", failed_variant["properties"])
        self.assertIn("result_sha256", failed_variant["properties"])
        self.assertIn("engine_version", failed_variant["properties"])


class MultiEngineExperimentTests(unittest.TestCase):
    @unittest.skipUnless(
        superatom_dependencies_available(),
        "install qalc[superatom] to run both numerical engines together",
    )
    def test_experiment_runs_all_engines_and_preserves_native_results(self) -> None:
        report = run_experiment(_experiment_config())
        self.assertEqual(report["schema"], "qalc.experiment-run-result")
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["status"], "succeeded")
        self.assertEqual(report["execution"]["task_count"], 3)
        self.assertEqual(report["execution"]["requested_workers"], 3)
        self.assertEqual(report["provenance"]["task_order"], ["core-chain", "superatom-residual", "furqan-gray-scott"])
        self.assertEqual([task["status"] for task in report["tasks"]], ["succeeded", "succeeded", "succeeded"])
        self.assertEqual(
            report["tasks"][0]["result"]["native_result"]["schema"],
            "qalc-core.simulation-result",
        )
        self.assertEqual(
            report["tasks"][1]["result"]["native_result"]["schema"],
            "superatom.run-results",
        )
        self.assertEqual(len(report["provenance"]["input_sha256"]), 64)
        self.assertEqual(report["provenance"]["input_manifest"]["schema"], "qalc.experiment")
        self.assertEqual(len(report["tasks"][0]["config_sha256"]), 64)
        self.assertEqual(report["tasks"][0]["engine_version"], "2.0.0")
        self.assertTrue(report["runtime"]["python_version"])
        json.dumps(report, allow_nan=False)

    def test_experiment_rejects_non_json_mapping_shapes(self) -> None:
        request = _experiment_config()
        request["tasks"][0]["config"][1] = "non-string key"
        with self.assertRaisesRegex(EngineError, "object keys must be strings"):
            run_experiment(request)

        request = _experiment_config()
        request["tasks"][0]["config"]["extension"] = (1, 2)
        with self.assertRaisesRegex(EngineError, "non-JSON value"):
            run_experiment(request)

    def test_parameter_sweep_expands_cartesian_grid_deterministically(self) -> None:
        config = {
            "schema": "qalc.experiment",
            "schema_version": 1,
            "experiment": {"id": "sweep-test", "title": "Small deterministic grid"},
            "execution": {"max_workers": 2},
            "tasks": [{
                "id": "core-grid",
                "engine": "qalc-core",
                "config": {"model": "periodic_chain", "n_sites": 8, "steps": 5, "dt": 0.02},
                "sweep": {"/n_sites": [8, 12], "/steps": [5, 10]},
            }],
        }
        with mock.patch(
            "qalc_engines.workflow.run_engine_in_workflow",
            side_effect=lambda engine_id, engine_config: {
                "schema": "test.result", "engine_id": engine_id, "config": dict(engine_config)
            },
        ):
            report = run_experiment(config)

        self.assertEqual(report["status"], "succeeded")
        self.assertEqual(report["execution"]["task_count"], 4)
        self.assertEqual(
            [task["task_id"] for task in report["tasks"]],
            ["core-grid-0001", "core-grid-0002", "core-grid-0003", "core-grid-0004"],
        )
        self.assertEqual(
            [task["sweep_values"] for task in report["tasks"]],
            [
                {"/n_sites": 8, "/steps": 5},
                {"/n_sites": 8, "/steps": 10},
                {"/n_sites": 12, "/steps": 5},
                {"/n_sites": 12, "/steps": 10},
            ],
        )
        self.assertEqual(report["provenance"]["input_manifest"]["tasks"][0]["sweep"]["/n_sites"], [8, 12])

    def test_parameter_sweep_rejects_missing_paths_and_task_explosion(self) -> None:
        config = {
            "schema": "qalc.experiment",
            "schema_version": 1,
            "tasks": [{
                "id": "core-grid", "engine": "qalc-core",
                "config": {"model": "periodic_chain", "n_sites": 8, "steps": 5, "dt": 0.02},
                "sweep": {"/not_a_field": [1, 2]},
            }],
        }
        with self.assertRaisesRegex(EngineError, "missing"):
            run_experiment(config)
        config["tasks"][0]["sweep"] = {"/n_sites": list(range(1, 18))}
        with self.assertRaisesRegex(EngineError, "at most 16"):
            run_experiment(config)

    def test_native_halted_run_is_failed_and_report_is_preserved(self) -> None:
        halted_result = {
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
        }
        request = {
            "schema": "qalc.experiment",
            "schema_version": 1,
            "experiment": {"id": "halted-furqan", "title": "Halted Furqan simulation"},
            "execution": {"max_workers": 1},
            "tasks": [{
                "id": "furqan-run",
                "engine": "furqan",
                "config": {
                    "solver_name": "navier_stokes",
                    "params": {"nx": 16, "ny": 16},
                    "total_time": 0.01,
                    "target_dt": 0.001,
                    "max_steps": 10,
                },
            }],
        }
        with mock.patch("qalc_engines.workflow.run_engine_in_workflow", return_value=halted_result):
            report = run_experiment(request)

        task = report["tasks"][0]
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["execution"]["failed_tasks"], 1)
        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["error"]["type"], "EngineExecutionHalted")
        self.assertEqual(task["result"], halted_result)
        self.assertEqual(len(task["result_sha256"]), 64)

    def test_experiment_runs_tasks_concurrently_and_keeps_input_order(self) -> None:
        barrier = threading.Barrier(3)

        def concurrent_runner(engine_id, config):
            barrier.wait(timeout=5)
            return {"schema": "test.result", "engine_id": engine_id, "config": dict(config)}

        with mock.patch("qalc_engines.workflow.run_engine_in_workflow", side_effect=concurrent_runner):
            report = run_experiment(_experiment_config())

        self.assertEqual(report["status"], "succeeded")
        self.assertEqual(report["execution"]["maximum_active_tasks_observed"], 3)
        self.assertEqual(
            [task["task_id"] for task in report["tasks"]],
            ["core-chain", "superatom-residual", "furqan-gray-scott"],
        )

    def test_experiment_captures_partial_failure_without_discarding_success(self) -> None:
        def mixed_runner(engine_id, config):
            if engine_id == "superatom-ti":
                raise RuntimeError("intentional test failure")
            return {"schema": "test.result", "engine_id": engine_id}

        with mock.patch("qalc_engines.workflow.run_engine_in_workflow", side_effect=mixed_runner):
            report = run_experiment(_experiment_config())

        self.assertEqual(report["status"], "partial_failure")
        self.assertEqual(report["execution"]["succeeded_tasks"], 2)
        self.assertEqual(report["execution"]["failed_tasks"], 1)
        self.assertEqual(report["tasks"][0]["status"], "succeeded")
        self.assertEqual(report["tasks"][1]["status"], "failed")
        self.assertEqual(report["tasks"][1]["error"]["type"], "RuntimeError")
        self.assertEqual(len(report["provenance"]["input_manifest"]["tasks"]), 3)
        self.assertEqual(len(report["tasks"][1]["config_sha256"]), 64)

    def test_experiment_rejects_duplicate_ids_and_excessive_workers(self) -> None:
        config = _experiment_config()
        config["tasks"][1]["id"] = config["tasks"][0]["id"]
        with self.assertRaisesRegex(EngineError, "duplicate task id"):
            run_experiment(config)
        config = _experiment_config()
        config["execution"]["max_workers"] = 99
        with self.assertRaisesRegex(EngineError, "max_workers"):
            run_experiment(config)

        config = {
            "schema": "qalc.experiment",
            "schema_version": 1,
            "tasks": [{
                "id": "core-grid", "engine": "qalc-core",
                "config": {"model": "periodic_chain", "n_sites": 8, "steps": 5, "dt": 0.02},
                "sweep": None,
            }],
        }
        with self.assertRaisesRegex(EngineError, "JSON object"):
            run_experiment(config)

        config = {
            "schema": "qalc.experiment",
            "schema_version": 1,
            "tasks": [
                {
                    "id": "duplicate", "engine": "qalc-core",
                    "config": {"model": "periodic_chain", "n_sites": 8, "steps": 5, "dt": 0.02},
                    "sweep": {"/n_sites": [8, 12]},
                },
                {
                    "id": "duplicate", "engine": "qalc-core",
                    "config": {"model": "periodic_chain", "n_sites": 12, "steps": 5, "dt": 0.02},
                },
            ],
        }
        with self.assertRaisesRegex(EngineError, "duplicate base task id"):
            run_experiment(config)

    @unittest.skipUnless(
        superatom_dependencies_available(),
        "install qalc[superatom] to run the joint-engine CLI test",
    )
    def test_cli_runs_joint_multi_engine_experiment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "experiment.json"
            output_path = root / "result.json"
            config_path.write_text(json.dumps(_experiment_config()), encoding="utf-8")
            code = qalc_cli.main([
                "experiment", "run", "--config", str(config_path),
                "--output", str(output_path),
            ])
            self.assertEqual(code, 0)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "succeeded")
            self.assertEqual(len(report["tasks"]), 3)


def tearDownModule() -> None:
    """Close the dedicated test client after API adapter coverage."""
    API_CLIENT.close()


if __name__ == "__main__":
    unittest.main()
