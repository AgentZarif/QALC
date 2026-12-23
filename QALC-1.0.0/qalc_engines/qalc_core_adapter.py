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


_INTEGER_FIELDS = {"steps", "n_sites", "order"}
_NUMERIC_FIELDS = {
    "dt", "hopping_eV", "onsite_eV", "lattice_spacing", "flux_density",
    "mass_offset", "exchange_eV", "norm_tolerance", "relative_energy_tolerance",
}
_VECTOR_FIELDS = {"initial_state_real", "initial_state_imag"}


def _validate_qalc_core_json_shape(value: Any, label: str = "configuration") -> None:
    """Reject non-JSON values and non-string keys before Pydantic coercion."""
    import math

    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise EngineError(f"QALC Core {label} object keys must be strings.")
            _validate_qalc_core_json_shape(child, f"{label}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _validate_qalc_core_json_shape(child, f"{label}[{index}]")
    elif value is None or isinstance(value, (str, bool, int)):
        return
    elif isinstance(value, float) and math.isfinite(value):
        return
    else:
        raise EngineError(f"QALC Core {label} contains a non-JSON value or non-finite number.")


def _validate_qalc_core_field_types(config: Mapping[str, Any]) -> None:
    """Keep the common engine API from accepting bool/string numeric coercions."""
    for field in _INTEGER_FIELDS:
        if field in config:
            value = config[field]
            if isinstance(value, bool) or not isinstance(value, int):
                raise EngineError(f"QALC Core {field} must be a JSON integer.")
    for field in _NUMERIC_FIELDS:
        if field in config:
            value = config[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EngineError(f"QALC Core {field} must be a JSON number.")
    for field in _VECTOR_FIELDS:
        if field in config and config[field] is not None:
            value = config[field]
            if not isinstance(value, list) or any(
                isinstance(item, bool) or not isinstance(item, (int, float))
                for item in value
            ):
                raise EngineError(
                    f"QALC Core {field} must be an array of JSON numbers or null."
                )


def run_qalc_core(config: Mapping[str, Any]) -> dict[str, Any]:
    """Run the existing QALC Core simulation API behind the common engine envelope."""
    from fastapi import HTTPException
    from pydantic import ValidationError

    from main_api import SimulationRequest, app, simulate

    if not isinstance(config, Mapping):
        raise EngineError("QALC Core configuration must be a JSON object.")
    _validate_qalc_core_json_shape(config)
    _validate_qalc_core_field_types(config)

    try:
        request = SimulationRequest.model_validate(dict(config))
        normalized = request.model_dump(mode="json")
        canonical = json.dumps(
            normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        report = simulate(request)
    except (HTTPException, ValidationError, TypeError, ValueError, OverflowError) as exc:
        raise EngineError(f"QALC Core simulation failed: {exc}") from exc
    except Exception as exc:
        raise EngineError(
            f"QALC Core simulation failed with {type(exc).__name__}."
        ) from exc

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
