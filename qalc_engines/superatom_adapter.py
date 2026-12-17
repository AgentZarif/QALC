"""QALC adapter for the maintained Superatom TI numerical workflow."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from .registry import EngineError
from .runner import superatom_dependency_status

QALC_ENGINE_RESULT_SCHEMA = "qalc.engine-run-result"
QALC_ENGINE_RESULT_SCHEMA_VERSION = 1
SUPERATOM_UPSTREAM_REPOSITORY = "https://github.com/AgentZarif/superatom-paper-research"
SUPERATOM_UPSTREAM_COMMIT = "932e7433a593336c39f877d2f19c5cc9b5536728"


def run_superatom(config: Mapping[str, Any]) -> dict[str, Any]:
    """Execute the native Superatom workflow and wrap it without altering its report."""
    runtime = superatom_dependency_status()
    if not runtime["available"]:
        missing = ", ".join(runtime["missing_requirements"])
        raise EngineError(
            "Superatom TI engine requirements are not met "
            f"({missing}). Install the optional engine dependencies with "
            f"{runtime['install_hint']}."
        )

    from .superatom_ti.workflow import execute_config

    native_report = execute_config(config)
    native_provenance = native_report["provenance"]
    engine_version = native_report["software"]["version"]

    result = {
        "schema": QALC_ENGINE_RESULT_SCHEMA,
        "schema_version": QALC_ENGINE_RESULT_SCHEMA_VERSION,
        "engine": {
            "id": "superatom-ti",
            "name": "Superatom TI Toolkit",
            "distribution": "superatom-ti-toolkit",
            "version": engine_version,
            "upstream_repository": SUPERATOM_UPSTREAM_REPOSITORY,
            "upstream_commit": SUPERATOM_UPSTREAM_COMMIT,
        },
        "native_result": {
            "schema": native_report["schema"],
            "schema_version": native_report["schema_version"],
            "report": native_report,
        },
        "provenance": {
            "configuration_sha256": native_provenance["config_sha256"],
            "executed_at_utc": native_provenance["executed_at_utc"],
            "native_schema": native_report["schema"],
            "native_schema_version": native_report["schema_version"],
        },
        "interpretation": {
            "native_report_preserved": True,
            "automatic_unit_conversion_performed": False,
            "numerical_results_automatically_certified": False,
            "note": (
                "Superatom native model, units, basis ordering, discretization, "
                "and scientific warnings are preserved in native_result.report."
            ),
        },
    }
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise EngineError(f"Superatom engine produced a non-strict-JSON result: {exc}") from exc
    return result
