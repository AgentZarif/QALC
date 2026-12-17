"""Regression tests for the QALC multi-engine contract and Superatom adapter."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import qalc_cli
from qalc_engines import (
    EngineError,
    get_engine_info,
    list_engines,
    run_engine,
    superatom_dependencies_available,
)
from qalc_engines.superatom_ti.workflow import execute_config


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


class EngineRegistryTests(unittest.TestCase):
    def test_registry_exposes_qalc_core_and_superatom(self) -> None:
        engines = list_engines()
        identifiers = {engine["id"] for engine in engines}
        self.assertEqual(identifiers, {"qalc-core", "superatom-ti"})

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
        self.assertEqual(identifiers, {"qalc-core", "superatom-ti"})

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


if __name__ == "__main__":
    unittest.main()
