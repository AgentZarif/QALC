"""Adapter for QALC Core's existing FastAPI simulation API."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
from typing import Any

from .registry import EngineError

QALC_ENGINE_RESULT_SCHEMA = "qalc.engine-run-result"
QALC_ENGINE_RESULT_SCHEMA_VERSION = 1


def run_qalc_core(config: Mapping[str, Any]) -> dict[str, Any]:
    """Run the existing QALC Core simulation API behind the common engine envelope."""
    from fastapi import HTTPException
    from pydantic import ValidationError

    from main_api import SimulationRequest, app, simulate

    try:
        request = SimulationRequest.model_validate(dict(config))
        normalized = request.model_dump(mode="json")
        canonical = json.dumps(
            normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        report = simulate(request)
    except (HTTPException, ValidationError, TypeError, ValueError, OverflowError) as exc:
        raise EngineError(f"QALC Core simulation failed: {exc}") from exc

    result = {
        "schema": QALC_ENGINE_RESULT_SCHEMA,
        "schema_version": QALC_ENGINE_RESULT_SCHEMA_VERSION,
        "engine": {
            "id": "qalc-core",
            "name": "QALC Core",
            "distribution": "qalc-research-prototype",
            "version": app.version,
        },
        "native_result": {
            "schema": "qalc-core.simulation-result",
            "schema_version": 1,
            "report": report,
        },
        "provenance": {
            "configuration_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
            "native_schema": "qalc-core.simulation-result",
            "native_schema_version": 1,
            "input_configuration": normalized,
        },
        "interpretation": {
            "native_report_preserved": True,
            "automatic_unit_conversion_performed": False,
            "numerical_results_automatically_certified": False,
            "note": (
                "The QALC Core simulation result and scope warnings are preserved. "
                "Units follow the native QALC Core conventions."
            ),
        },
    }
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise EngineError(f"QALC Core produced a non-strict-JSON result: {exc}") from exc
    return result
