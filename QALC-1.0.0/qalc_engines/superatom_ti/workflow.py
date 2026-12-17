"""Reproducible, configuration-driven researcher workflows.

The workflow layer orchestrates the maintained numerical API. It does not
change the underlying physical model or turn numerical diagnostics into proofs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import platform
import re
from typing import Any, Mapping

import numpy as np
import scipy

from . import api


RESULT_SCHEMA = "superatom.run-results"
RESULT_SCHEMA_VERSION = 1
_CONFIG_KEYS = {"schema_version", "study", "model", "calculations"}
_STUDY_KEYS = {"title", "description", "author", "reference", "tags"}
_MODEL_KEYS = {"A", "B", "M", "units"}
_UNIT_KEYS = {"energy", "length", "convention"}
_CALCULATION_KEYS = {"id", "operation", "parameters", "model_overrides"}

_NUMBER_PARAMETERS = {
    "energy", "j", "radius", "radius_min", "radius_max", "energy_min",
    "energy_max", "tolerance", "lower", "upper", "residual_tolerance",
    "position_tolerance", "exact_residual_tolerance",
    "comparison_tolerance", "imaginary_height",
}
_INTEGER_PARAMETERS = {
    "samples", "max_samples", "n", "exact_samples", "max_states",
}
_INTEGER_ARRAY_PARAMETERS = {
    "grid_sizes", "sample_budgets", "contour_resolutions",
}
_STRING_ENUM_PARAMETERS = {
    "strategy": {"adaptive", "grid"},
    "exact_strategy": {"adaptive", "grid"},
    "scan_variable": {"radius", "energy"},
}


def _validate_parameter_types(parameters: Mapping[str, Any], label: str) -> None:
    for key, value in parameters.items():
        if value is None:
            continue
        if key == "parity":
            if isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 1):
                raise WorkflowConfigError(f"{label}.parity must be the integer -1 or +1")
        elif key in _NUMBER_PARAMETERS:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise WorkflowConfigError(f"{label}.{key} must be a JSON number")
            try:
                finite = math.isfinite(float(value))
            except (OverflowError, ValueError):
                finite = False
            if not finite:
                raise WorkflowConfigError(f"{label}.{key} must be finite")
        elif key in _INTEGER_PARAMETERS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise WorkflowConfigError(f"{label}.{key} must be a JSON integer")
        elif key in _INTEGER_ARRAY_PARAMETERS:
            if not isinstance(value, list) or any(
                isinstance(item, bool) or not isinstance(item, int) for item in value
            ):
                raise WorkflowConfigError(f"{label}.{key} must be an array of JSON integers")
        elif key in _STRING_ENUM_PARAMETERS:
            choices = _STRING_ENUM_PARAMETERS[key]
            if not isinstance(value, str) or value not in choices:
                raise WorkflowConfigError(
                    f"{label}.{key} must be one of: {', '.join(sorted(choices))}"
                )

# Operation names are deliberately stable and map directly to public API calls.
_OPERATION_PARAMETERS = {
    "residual": (
        {"energy", "j", "parity", "radius"},
        {"energy", "j", "parity", "radius"},
    ),
    "zero_modes": (
        {"j", "parity", "radius_min", "radius_max"},
        {"j", "parity", "radius_min", "radius_max", "samples", "tolerance",
         "strategy", "max_samples"},
    ),
    "spectrum": (
        {"j", "parity", "radius", "energy_min", "energy_max"},
        {"j", "parity", "radius", "energy_min", "energy_max", "samples",
         "tolerance", "strategy", "max_samples"},
    ),
    "fd_spectrum": (
        {"j", "parity", "radius", "energy_min", "energy_max"},
        {"j", "parity", "radius", "energy_min", "energy_max", "n"},
    ),
    "fd_eigensystem": (
        {"j", "parity", "radius", "energy_min", "energy_max"},
        {"j", "parity", "radius", "energy_min", "energy_max", "n", "max_states"},
    ),
    "convergence": (
        {"j", "parity", "radius", "energy_min", "energy_max"},
        {"j", "parity", "radius", "energy_min", "energy_max", "grid_sizes"},
    ),
    "compare": (
        {"j", "parity", "radius", "energy_min", "energy_max"},
        {"j", "parity", "radius", "energy_min", "energy_max", "grid_sizes",
         "exact_samples", "exact_residual_tolerance", "comparison_tolerance",
         "exact_strategy", "exact_max_samples"},
    ),
    "stability": (
        {"j", "parity", "scan_variable", "lower", "upper"},
        {"j", "parity", "scan_variable", "lower", "upper", "radius",
         "samples", "sample_budgets", "residual_tolerance",
         "position_tolerance"},
    ),
    "contour_count": (
        {"j", "parity", "radius", "energy_min", "energy_max"},
        {"j", "parity", "radius", "energy_min", "energy_max",
         "imaginary_height", "contour_resolutions"},
    ),
}


class WorkflowConfigError(ValueError):
    """Raised when a researcher workflow configuration is invalid."""


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise WorkflowConfigError(f"{label} must be a JSON object")
    if any(not isinstance(key, str) for key in value):
        raise WorkflowConfigError(f"{label} keys must be strings")
    return value


def _check_keys(
    value: Mapping[str, Any],
    label: str,
    required: set[str],
    allowed: set[str],
) -> None:
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - allowed)
    if missing:
        raise WorkflowConfigError(f"{label} is missing required field(s): {', '.join(missing)}")
    if unknown:
        raise WorkflowConfigError(f"{label} contains unsupported field(s): {', '.join(unknown)}")


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowConfigError(f"{label} must be a non-empty string")
    return value.strip()


def _validate_config(config: Mapping[str, Any]) -> tuple[dict, api.TIModel, dict]:
    root = _mapping(config, "configuration")
    _check_keys(root, "configuration", _CONFIG_KEYS, _CONFIG_KEYS)

    if isinstance(root["schema_version"], bool) or root["schema_version"] != 1:
        raise WorkflowConfigError("schema_version must be the integer 1")

    study = dict(_mapping(root["study"], "study"))
    _check_keys(study, "study", {"title"}, _STUDY_KEYS)
    study["title"] = _nonempty_string(study["title"], "study.title")
    for key in ("description", "author", "reference"):
        if key in study:
            study[key] = _nonempty_string(study[key], f"study.{key}")
    if "tags" in study:
        if not isinstance(study["tags"], list) or any(
            not isinstance(item, str) or not item.strip() for item in study["tags"]
        ):
            raise WorkflowConfigError("study.tags must be an array of non-empty strings")
        study["tags"] = [item.strip() for item in study["tags"]]

    model_data = dict(_mapping(root["model"], "model"))
    _check_keys(model_data, "model", _MODEL_KEYS, _MODEL_KEYS)
    units = dict(_mapping(model_data["units"], "model.units"))
    _check_keys(units, "model.units", {"energy", "length"}, _UNIT_KEYS)
    units["energy"] = _nonempty_string(units["energy"], "model.units.energy")
    units["length"] = _nonempty_string(units["length"], "model.units.length")
    if "convention" in units:
        units["convention"] = _nonempty_string(units["convention"], "model.units.convention")

    for parameter_name in ("A", "B", "M"):
        value = model_data.get(parameter_name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise WorkflowConfigError(f"model.{parameter_name} must be a JSON number")
    try:
        model = api.TIModel(A=model_data["A"], B=model_data["B"], M=model_data["M"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise WorkflowConfigError(f"invalid model parameters: {exc}") from exc

    calculations = root["calculations"]
    if not isinstance(calculations, list) or not calculations:
        raise WorkflowConfigError("calculations must be a non-empty array")
    seen_ids: set[str] = set()
    normalized_calculations = []
    for index, raw in enumerate(calculations):
        item = dict(_mapping(raw, f"calculations[{index}]"))
        _check_keys(
            item, f"calculations[{index}]",
            {"id", "operation", "parameters"}, _CALCULATION_KEYS,
        )
        calc_id = _nonempty_string(item["id"], f"calculations[{index}].id")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", calc_id):
            raise WorkflowConfigError(
                f"calculations[{index}].id must be 1-64 characters using letters, "
                "numbers, dot, underscore, or hyphen"
            )
        if calc_id in seen_ids:
            raise WorkflowConfigError(f"duplicate calculation id: {calc_id}")
        seen_ids.add(calc_id)

        operation = _nonempty_string(item["operation"], f"calculations[{index}].operation")
        if operation not in _OPERATION_PARAMETERS:
            supported = ", ".join(sorted(_OPERATION_PARAMETERS))
            raise WorkflowConfigError(
                f"calculations[{index}] has unsupported operation {operation!r}; "
                f"supported operations: {supported}"
            )
        params = dict(_mapping(item["parameters"], f"calculations[{index}].parameters"))
        required, allowed = _OPERATION_PARAMETERS[operation]
        _check_keys(
            params, f"calculations[{index}].parameters", required, allowed
        )
        _validate_parameter_types(params, f"calculations[{index}].parameters")
        if any(value is None for value in params.values()):
            raise WorkflowConfigError(
                f"calculations[{index}].parameters cannot contain null values; "
                "omit optional fields to use their defaults"
            )

        overrides = dict(_mapping(item.get("model_overrides", {}), f"calculations[{index}].model_overrides"))
        if "model_overrides" in item and not overrides:
            raise WorkflowConfigError(
                f"calculations[{index}].model_overrides must contain at least one of A, B, or M"
            )
        allowed_overrides = {"A", "B", "M"}
        unknown_overrides = sorted(set(overrides) - allowed_overrides)
        if unknown_overrides:
            raise WorkflowConfigError(
                f"calculations[{index}].model_overrides contains unsupported field(s): "
                f"{', '.join(unknown_overrides)}"
            )
        for parameter_name, value in overrides.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise WorkflowConfigError(
                    f"calculations[{index}].model_overrides.{parameter_name} must be a JSON number"
                )
        try:
            effective_model = api.TIModel(
                A=overrides.get("A", model.A),
                B=overrides.get("B", model.B),
                M=overrides.get("M", model.M),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise WorkflowConfigError(
                f"invalid model override in calculation {calc_id!r}: {exc}"
            ) from exc

        normalized_calculations.append({
            "id": calc_id,
            "operation": operation,
            "parameters": params,
            "model_overrides": {
                key: getattr(effective_model, key) for key in sorted(overrides)
            },
        })

    normalized = {
        "schema_version": 1,
        "study": study,
        "model": {
            "A": model.A,
            "B": model.B,
            "M": model.M,
            "units": units,
        },
        "calculations": normalized_calculations,
    }
    return normalized, model, units


def _execute(model: api.TIModel, operation: str, p: Mapping[str, Any]) -> Any:
    if operation == "residual":
        return api.determinant_residual(
            model, p["energy"], p["j"], p["parity"], p["radius"]
        )
    if operation == "zero_modes":
        return api.scan_zero_modes(
            model, p["j"], p["parity"], p["radius_min"], p["radius_max"],
            samples=p.get("samples", 1200),
            tolerance=p.get("tolerance", 1e-7),
            strategy=p.get("strategy", "adaptive"),
            max_samples=p.get("max_samples"),
        )
    if operation == "spectrum":
        return api.scan_energy_levels(
            model, p["j"], p["parity"], p["radius"], p["energy_min"], p["energy_max"],
            samples=p.get("samples", 1800),
            tolerance=p.get("tolerance", 1e-7),
            strategy=p.get("strategy", "adaptive"),
            max_samples=p.get("max_samples"),
        )
    if operation == "fd_spectrum":
        return api.finite_difference_levels(
            model, p["j"], p["parity"], p["radius"],
            p["energy_min"], p["energy_max"], n=p.get("n", 240),
        )
    if operation == "fd_eigensystem":
        return api.finite_difference_eigensystem(
            model, p["j"], p["parity"], p["radius"],
            p["energy_min"], p["energy_max"],
            n=p.get("n", 240), max_states=p.get("max_states", 64),
        )
    if operation == "convergence":
        return api.convergence_study(
            model, p["j"], p["parity"], p["radius"],
            p["energy_min"], p["energy_max"],
            grid_sizes=tuple(p.get("grid_sizes", (80, 160, 320))),
        )
    if operation == "compare":
        return api.compare_spectra(
            model, p["j"], p["parity"], p["radius"],
            p["energy_min"], p["energy_max"],
            grid_sizes=tuple(p.get("grid_sizes", (80, 160, 320))),
            exact_samples=p.get("exact_samples", 2401),
            exact_residual_tolerance=p.get("exact_residual_tolerance", 1e-7),
            comparison_tolerance=p.get("comparison_tolerance", 1e-3),
            exact_strategy=p.get("exact_strategy", "adaptive"),
            exact_max_samples=p.get("exact_max_samples"),
        )
    if operation == "stability":
        budgets = p.get("sample_budgets")
        return api.resolution_stability_study(
            model, p["j"], p["parity"], p["scan_variable"],
            p["lower"], p["upper"], radius=p.get("radius"),
            samples=p.get("samples", 401),
            sample_budgets=tuple(budgets) if budgets is not None else None,
            residual_tolerance=p.get("residual_tolerance", 1e-7),
            position_tolerance=p.get("position_tolerance", 1e-5),
        )
    if operation == "contour_count":
        return api.argument_principle_study(
            model, p["j"], p["parity"], p["radius"],
            p["energy_min"], p["energy_max"],
            imaginary_height=p.get("imaginary_height", 0.2),
            contour_resolutions=tuple(p.get("contour_resolutions", (32, 64, 128, 256))),
        )
    raise WorkflowConfigError(f"internal error: unimplemented operation {operation!r}")


def execute_config(config: Mapping[str, Any]) -> dict:
    """Execute a version-1 JSON-compatible multi-calculation study.

    The returned report embeds the normalized input, a SHA-256 configuration
    fingerprint, runtime versions, units supplied by the researcher, and each
    calculation result. Units are metadata only: no automatic conversion is
    performed.
    """
    normalized, model, units = _validate_config(config)
    try:
        canonical = json.dumps(
            normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise WorkflowConfigError(f"configuration must contain only finite JSON values: {exc}") from exc

    energy_unit = units["energy"]
    length_unit = units["length"]
    calculation_results = []
    for item in normalized["calculations"]:
        try:
            overrides = item["model_overrides"]
            calculation_model = api.TIModel(
                A=overrides.get("A", model.A),
                B=overrides.get("B", model.B),
                M=overrides.get("M", model.M),
            )
            result = _execute(calculation_model, item["operation"], item["parameters"])
            # Reject non-standard NaN/Infinity values before a report is returned.
            json.dumps(result, allow_nan=False)
            if isinstance(result, dict):
                scientific_status = result.get("status", "completed")
            else:
                scientific_status = "completed"
            calculation_results.append({
                "id": item["id"],
                "operation": item["operation"],
                "execution_status": "completed",
                "scientific_status": scientific_status,
                "model": {
                    "parameters": {
                        "A": calculation_model.A,
                        "B": calculation_model.B,
                        "M": calculation_model.M,
                    },
                    "dimensionless": {"q_4BM_over_A2": calculation_model.q},
                    "units": {
                        "energy": energy_unit,
                        "length": length_unit,
                        "A": f"{energy_unit}*{length_unit}",
                        "B": f"{energy_unit}*{length_unit}^2",
                        "M": energy_unit,
                        "radius": length_unit,
                    },
                },
                "result": result,
            })
        except (TypeError, ValueError, FloatingPointError, OverflowError) as exc:
            raise WorkflowConfigError(
                f"calculation {item['id']!r} ({item['operation']}) failed: {exc}"
            ) from exc

    report = {
        "schema": RESULT_SCHEMA,
        "schema_version": RESULT_SCHEMA_VERSION,
        "software": {
            "name": "Superatom TI Toolkit",
            "distribution": "superatom-ti-toolkit",
            "version": api.__version__,
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine_architecture": platform.machine(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "study": normalized["study"],
        "model": {
            "parameters": {"A": model.A, "B": model.B, "M": model.M},
            "dimensionless": {"q_4BM_over_A2": model.q},
            "units": {
                "energy": energy_unit,
                "length": length_unit,
                "A": f"{energy_unit}*{length_unit}",
                "B": f"{energy_unit}*{length_unit}^2",
                "M": energy_unit,
                "radius": length_unit,
                "convention": units.get("convention", "hbar=1; user-supplied consistent units"),
                "conversion_performed": False,
            },
        },
        "provenance": {
            "config_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_configuration": normalized,
        },
        "calculations": calculation_results,
        "interpretation": {
            "numerical_results_are_not_automatically_certified": True,
            "unit_strings_are_metadata_only": True,
            "review_warnings_in_each_result": True,
        },
    }
    # Ensure callers can serialize with strict JSON encoders.
    try:
        json.dumps(report, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise WorkflowConfigError(f"workflow produced a non-JSON result: {exc}") from exc
    return report
