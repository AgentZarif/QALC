"""QALC adapter for the maintained Superatom TI numerical workflow."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any

from .registry import EngineError
from .runner import superatom_dependency_status

QALC_ENGINE_RESULT_SCHEMA = "qalc.engine-run-result"
QALC_ENGINE_RESULT_SCHEMA_VERSION = 1
SUPERATOM_UPSTREAM_REPOSITORY = "https://github.com/AgentZarif/superatom-paper-research"
SUPERATOM_UPSTREAM_COMMIT = "932e7433a593336c39f877d2f19c5cc9b5536728"

_SUPPORTED_OPERATIONS = {
    "residual",
    "zero_modes",
    "spectrum",
    "fd_spectrum",
    "fd_eigensystem",
    "convergence",
    "compare",
    "stability",
    "contour_count",
}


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
_INTEGER_PARAMETERS = {"samples", "max_samples", "n", "exact_samples", "max_states"}
_INTEGER_ARRAY_PARAMETERS = {"grid_sizes", "sample_budgets", "contour_resolutions"}
_STRING_ENUM_PARAMETERS = {
    "strategy": {"adaptive", "grid"},
    "exact_strategy": {"adaptive", "grid"},
    "scan_variable": {"radius", "energy"},
}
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


def _require_object_fields(
    value: Any,
    label: str,
    *,
    required: set[str],
    allowed: set[str],
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise EngineError(f"Superatom {label} must be a JSON object.")
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - allowed)
    if missing:
        raise EngineError(f"Superatom {label} is missing required fields: {', '.join(missing)}.")
    if unknown:
        raise EngineError(f"Superatom {label} contains unsupported fields: {', '.join(unknown)}.")
    return value


def _validate_preflight_parameter_types(parameters: Mapping[str, Any], label: str) -> None:
    for key, value in parameters.items():
        if value is None:
            raise EngineError(f"Superatom {label}.{key} cannot be null; omit optional fields to use defaults.")
        if key == "parity":
            if isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 1):
                raise EngineError(f"Superatom {label}.parity must be the integer -1 or +1.")
        elif key in _NUMBER_PARAMETERS:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EngineError(f"Superatom {label}.{key} must be a JSON number.")
            try:
                finite = math.isfinite(float(value))
            except (OverflowError, ValueError):
                finite = False
            if not finite:
                raise EngineError(f"Superatom {label}.{key} must be finite.")
        elif key in _INTEGER_PARAMETERS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise EngineError(f"Superatom {label}.{key} must be a JSON integer.")
        elif key in _INTEGER_ARRAY_PARAMETERS:
            if not isinstance(value, list):
                raise EngineError(f"Superatom {label}.{key} must be an array of JSON integers.")
            if len(value) > 4:
                raise EngineError(f"Superatom {label}.{key} exceeds the four-item work-policy cap.")
            if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
                raise EngineError(f"Superatom {label}.{key} must be an array of JSON integers.")
        elif key in _STRING_ENUM_PARAMETERS:
            choices = _STRING_ENUM_PARAMETERS[key]
            if not isinstance(value, str) or value not in choices:
                raise EngineError(
                    f"Superatom {label}.{key} must be one of: {', '.join(sorted(choices))}."
                )


def _validate_superatom_config_shape(config: Mapping[str, Any]) -> None:
    """Mirror the upstream v1 input contract without importing NumPy/SciPy."""
    root = _require_object_fields(
        config, "configuration", required=_CONFIG_KEYS, allowed=_CONFIG_KEYS
    )
    version = root.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise EngineError("Superatom schema_version must be the integer 1.")

    study = _require_object_fields(
        root.get("study"), "study", required={"title"}, allowed=_STUDY_KEYS
    )
    for field in ("title", "description", "author", "reference"):
        if field in study and (not isinstance(study[field], str) or not study[field].strip()):
            raise EngineError(f"Superatom study.{field} must be a non-empty string.")
    if "tags" in study and (
        not isinstance(study["tags"], list)
        or any(not isinstance(tag, str) or not tag.strip() for tag in study["tags"])
    ):
        raise EngineError("Superatom study.tags must be an array of non-empty strings.")

    model = _require_object_fields(
        root.get("model"), "model", required=_MODEL_KEYS, allowed=_MODEL_KEYS
    )
    _validate_model_conditioning(model, "model")
    units = _require_object_fields(
        model.get("units"), "model.units",
        required={"energy", "length"}, allowed=_UNIT_KEYS,
    )
    for field in ("energy", "length", "convention"):
        if field in units and (not isinstance(units[field], str) or not units[field].strip()):
            raise EngineError(f"Superatom model.units.{field} must be a non-empty string.")

    calculations = root.get("calculations")
    if not isinstance(calculations, list) or not calculations:
        raise EngineError("Superatom calculations must be a non-empty array.")
    if len(calculations) > SUPERATOM_RESOURCE_POLICY["max_calculations"]:
        raise EngineError(
            "Superatom study exceeds QALC's maximum of "
            f"{SUPERATOM_RESOURCE_POLICY['max_calculations']} calculations."
        )
    seen_ids: set[str] = set()
    for index, raw in enumerate(calculations):
        label = f"calculations[{index}]"
        item = _require_object_fields(
            raw, label,
            required={"id", "operation", "parameters"},
            allowed=_CALCULATION_KEYS,
        )
        calculation_id = item["id"]
        if (
            not isinstance(calculation_id, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", calculation_id)
        ):
            raise EngineError(f"Superatom {label}.id must be a valid 1-64 character identifier.")
        if calculation_id in seen_ids:
            raise EngineError(f"Superatom configuration contains duplicate calculation id {calculation_id!r}.")
        seen_ids.add(calculation_id)

        operation = item["operation"]
        if not isinstance(operation, str) or operation not in _OPERATION_PARAMETERS:
            raise EngineError(
                f"Superatom {label}.operation must be one of the supported operations: "
                f"{', '.join(sorted(_OPERATION_PARAMETERS))}."
            )
        required_parameters, allowed_parameters = _OPERATION_PARAMETERS[operation]
        parameters = _require_object_fields(
            item["parameters"], f"{label}.parameters",
            required=required_parameters, allowed=allowed_parameters,
        )
        _validate_preflight_parameter_types(parameters, f"{label}.parameters")

        overrides = item.get("model_overrides")
        if "model_overrides" in item:
            overrides = _require_object_fields(
                overrides, f"{label}.model_overrides",
                required=set(),
                allowed={"A", "B", "M"},
            )
            if not overrides:
                raise EngineError(f"Superatom {label}.model_overrides must not be empty.")
            for name, value in overrides.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise EngineError(f"Superatom {label}.model_overrides.{name} must be a JSON number.")
            effective_model = dict(model)
            effective_model.update(overrides)
            _validate_model_conditioning(effective_model, f"{label}.model_overrides")


def _assert_strict_json_shape(value: Any, label: str = "configuration") -> None:
    """Reject Python-only values before preflight or optional-runtime checks."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise EngineError(f"Superatom {label} object keys must be strings.")
            _assert_strict_json_shape(child, f"{label}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_strict_json_shape(child, f"{label}[{index}]")
    elif value is None or isinstance(value, (str, bool, int)):
        return
    elif isinstance(value, float) and math.isfinite(value):
        return
    else:
        raise EngineError(
            f"Superatom {label} contains a non-JSON value or non-finite number."
        )


SUPERATOM_RESOURCE_POLICY = {
    "max_calculations": 8,
    "max_angular_momentum_j": 100.5,
    "max_base_scan_samples": 5000,
    "max_adaptive_scan_samples": 40000,
    "max_fd_grid_points": 1500,
    "max_fd_grid_square_work": 4_000_000,
    "max_stability_budgets": 4,
    "max_stability_base_samples": 625,
    "max_stability_total_samples": 60_000,
    "max_contour_resolutions": 4,
    "max_contour_points_per_side": 4096,
    "max_contour_total_points": 32_768,
    "max_total_work_units": 8_000_000,
}


def superatom_resource_policy() -> dict[str, int]:
    """Return a copy of QALC's adapter-level Superatom work limits."""
    return dict(SUPERATOM_RESOURCE_POLICY)


def _integer_budget(
    value: Any,
    label: str,
    *,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EngineError(f"Superatom {label} must be an integer.")
    if not minimum <= value <= maximum:
        raise EngineError(
            f"Superatom {label} must be between {minimum} and {maximum}."
        )
    return value


def _sequence_budget(
    value: Any,
    label: str,
    *,
    minimum_items: int,
    maximum_items: int,
    minimum_value: int,
    maximum_value: int,
) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise EngineError(f"Superatom {label} must be an array of integers.")
    if not minimum_items <= len(value) <= maximum_items:
        raise EngineError(
            f"Superatom {label} must contain {minimum_items} to {maximum_items} values."
        )
    values = tuple(
        _integer_budget(
            item, f"{label}[{index}]",
            minimum=minimum_value, maximum=maximum_value,
        )
        for index, item in enumerate(value)
    )
    if any(right <= left for left, right in zip(values, values[1:])):
        raise EngineError(f"Superatom {label} must be strictly increasing.")
    return values


def _validate_model_conditioning(model: Mapping[str, Any], label: str) -> None:
    values = {}
    for name in ("A", "B", "M"):
        value = model.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EngineError(f"Superatom {label}.{name} must be a JSON number.")
        try:
            number = float(value)
        except (OverflowError, ValueError) as exc:
            raise EngineError(f"Superatom {label}.{name} must be a finite positive number.") from exc
        if not math.isfinite(number) or number <= 0:
            raise EngineError(f"Superatom {label}.{name} must be finite and positive.")
        values[name] = number
    try:
        dimensionless_q = 4.0 * values["B"] * values["M"] / (values["A"] * values["A"])
    except (OverflowError, ZeroDivisionError) as exc:
        raise EngineError(
            f"Superatom {label} produces a numerically singular dimensionless parameter."
        ) from exc
    if not math.isfinite(dimensionless_q) or dimensionless_q <= 0:
        raise EngineError(
            f"Superatom {label} produces a non-finite or underflowed dimensionless parameter."
        )


def validate_superatom_workload(config: Mapping[str, Any]) -> dict[str, Any]:
    """Preflight a Superatom study against QALC's bounded local-work policy.

    The upstream toolkit remains responsible for physics-domain validation.
    These adapter limits bound study count, numerical grid/sample sizes and an
    aggregate work estimate before any expensive numerical calculation starts.
    """
    if not isinstance(config, Mapping):
        raise EngineError("Superatom configuration must be a JSON object.")
    # Check top-level work cardinality before recursively validating every
    # value in a potentially oversized user-supplied study.
    calculations_hint = config.get("calculations")
    if (
        isinstance(calculations_hint, list)
        and len(calculations_hint) > SUPERATOM_RESOURCE_POLICY["max_calculations"]
    ):
        raise EngineError(
            "Superatom study exceeds QALC's maximum of "
            f"{SUPERATOM_RESOURCE_POLICY['max_calculations']} calculations."
        )
    if isinstance(calculations_hint, list):
        for index, calculation in enumerate(calculations_hint):
            if not isinstance(calculation, Mapping):
                continue
            parameters_hint = calculation.get("parameters")
            if not isinstance(parameters_hint, Mapping):
                continue
            for parameter_name in _INTEGER_ARRAY_PARAMETERS:
                value_hint = parameters_hint.get(parameter_name)
                if isinstance(value_hint, (list, tuple)) and len(value_hint) > 4:
                    raise EngineError(
                        f"Superatom calculations[{index}].parameters.{parameter_name} "
                        "exceeds the four-item work-policy cap."
                    )
    _assert_strict_json_shape(config)
    _validate_superatom_config_shape(config)
    model = config["model"]
    calculations = config["calculations"]
    if not isinstance(calculations, list) or not calculations:
        raise EngineError("Superatom calculations must be a non-empty array.")
    if len(calculations) > SUPERATOM_RESOURCE_POLICY["max_calculations"]:
        raise EngineError(
            "Superatom study exceeds QALC's maximum of "
            f"{SUPERATOM_RESOURCE_POLICY['max_calculations']} calculations."
        )

    work_units = 0
    effective_limits: list[dict[str, Any]] = []
    for index, raw in enumerate(calculations):
        label = f"calculations[{index}]"
        if not isinstance(raw, Mapping):
            raise EngineError(f"Superatom {label} must be a JSON object.")
        operation = raw.get("operation")
        parameters = raw.get("parameters")
        if not isinstance(operation, str) or operation not in _SUPPORTED_OPERATIONS:
            raise EngineError(
                f"Superatom {label}.operation must be one of the supported operations: "
                f"{', '.join(sorted(_SUPPORTED_OPERATIONS))}."
            )
        if not isinstance(parameters, Mapping):
            raise EngineError(f"Superatom {label}.parameters must be a JSON object.")
        p = parameters
        overrides = raw.get("model_overrides", {})
        if not isinstance(overrides, Mapping):
            raise EngineError(f"Superatom {label}.model_overrides must be a JSON object.")
        unknown_overrides = sorted(set(overrides) - {"A", "B", "M"})
        if unknown_overrides:
            raise EngineError(
                f"Superatom {label}.model_overrides contains unsupported fields: "
                f"{', '.join(unknown_overrides)}."
            )
        for model_name, override in overrides.items():
            if isinstance(override, bool) or not isinstance(override, (int, float)):
                raise EngineError(
                    f"Superatom {label}.model_overrides.{model_name} must be a JSON number."
                )
        if overrides:
            effective_model = dict(model)
            effective_model.update(overrides)
            _validate_model_conditioning(effective_model, f"{label}.model_overrides")
        if "j" in p:
            j_value = p["j"]
            if isinstance(j_value, bool) or not isinstance(j_value, (int, float)):
                raise EngineError(
                    f"Superatom {label}.parameters.j must be a finite JSON number."
                )
            try:
                j_number = float(j_value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise EngineError(
                    f"Superatom {label}.parameters.j must be finite and in "
                    f"(0, {SUPERATOM_RESOURCE_POLICY['max_angular_momentum_j']}]."
                ) from exc
            if (
                not math.isfinite(j_number)
                or not 0.0 < j_number <= SUPERATOM_RESOURCE_POLICY["max_angular_momentum_j"]
            ):
                raise EngineError(
                    f"Superatom {label}.parameters.j must be finite and in "
                    f"(0, {SUPERATOM_RESOURCE_POLICY['max_angular_momentum_j']}]."
                )
        cost = 1
        limits: dict[str, Any] = {"id": raw.get("id"), "operation": operation}

        if operation in {"zero_modes", "spectrum"}:
            default_samples = 1200 if operation == "zero_modes" else 1800
            samples = _integer_budget(
                p.get("samples", default_samples), f"{label}.parameters.samples",
                minimum=5, maximum=SUPERATOM_RESOURCE_POLICY["max_base_scan_samples"],
            )
            strategy = p.get("strategy", "adaptive")
            if not isinstance(strategy, str) or strategy not in {"adaptive", "grid"}:
                raise EngineError(f"Superatom {label}.parameters.strategy is unsupported.")
            if strategy == "adaptive":
                default_max = min(200_000, 8 * (samples - 1) + 1)
                max_samples = _integer_budget(
                    p.get("max_samples", default_max),
                    f"{label}.parameters.max_samples",
                    minimum=samples,
                    maximum=SUPERATOM_RESOURCE_POLICY["max_adaptive_scan_samples"],
                )
                cost = max_samples
                limits.update({"samples": samples, "effective_samples": max_samples})
            else:
                if "max_samples" in p:
                    raise EngineError(
                        f"Superatom {label}.parameters.max_samples is only valid for adaptive scans."
                    )
                cost = samples
                limits.update({"samples": samples, "effective_samples": samples})

        elif operation in {"fd_spectrum", "fd_eigensystem"}:
            n = _integer_budget(
                p.get("n", 240), f"{label}.parameters.n",
                minimum=10, maximum=SUPERATOM_RESOURCE_POLICY["max_fd_grid_points"],
            )
            if operation == "fd_eigensystem":
                _integer_budget(
                    p.get("max_states", 64), f"{label}.parameters.max_states",
                    minimum=1, maximum=128,
                )
                cost = 2 * n * n
            else:
                cost = n * n
            limits.update({"grid_points": n, "work_units": cost})

        elif operation == "convergence":
            grids = _sequence_budget(
                p.get("grid_sizes", [80, 160, 320]),
                f"{label}.parameters.grid_sizes",
                minimum_items=2,
                maximum_items=4,
                minimum_value=10,
                maximum_value=SUPERATOM_RESOURCE_POLICY["max_fd_grid_points"],
            )
            cost = sum(n * n for n in grids)
            if cost > SUPERATOM_RESOURCE_POLICY["max_fd_grid_square_work"]:
                raise EngineError(
                    f"Superatom {label}.parameters.grid_sizes exceed QALC's "
                    "finite-difference convergence work limit."
                )
            limits.update({"grid_sizes": list(grids), "work_units": cost})

        elif operation == "compare":
            grids = _sequence_budget(
                p.get("grid_sizes", [80, 160, 320]),
                f"{label}.parameters.grid_sizes",
                minimum_items=2,
                maximum_items=4,
                minimum_value=10,
                maximum_value=SUPERATOM_RESOURCE_POLICY["max_fd_grid_points"],
            )
            if sum(n * n for n in grids) > SUPERATOM_RESOURCE_POLICY["max_fd_grid_square_work"]:
                raise EngineError(
                    f"Superatom {label}.parameters.grid_sizes exceed QALC's "
                    "finite-difference comparison work limit."
                )
            exact_samples = _integer_budget(
                p.get("exact_samples", 2401),
                f"{label}.parameters.exact_samples",
                minimum=5,
                maximum=SUPERATOM_RESOURCE_POLICY["max_base_scan_samples"],
            )
            strategy = p.get("exact_strategy", "adaptive")
            if not isinstance(strategy, str) or strategy not in {"adaptive", "grid"}:
                raise EngineError(f"Superatom {label}.parameters.exact_strategy is unsupported.")
            if strategy == "adaptive":
                default_max = min(200_000, 8 * (exact_samples - 1) + 1)
                exact_max = _integer_budget(
                    p.get("exact_max_samples", default_max),
                    f"{label}.parameters.exact_max_samples",
                    minimum=exact_samples,
                    maximum=SUPERATOM_RESOURCE_POLICY["max_adaptive_scan_samples"],
                )
                cost = sum(n * n for n in grids) + exact_max
                limits["exact_effective_samples"] = exact_max
            else:
                if "exact_max_samples" in p:
                    raise EngineError(
                        f"Superatom {label}.parameters.exact_max_samples is only valid for adaptive scans."
                    )
                cost = sum(n * n for n in grids) + exact_samples
                limits["exact_effective_samples"] = exact_samples
            limits.update({"grid_sizes": list(grids), "exact_samples": exact_samples})

        elif operation == "stability":
            samples = _integer_budget(
                p.get("samples", 401),
                f"{label}.parameters.samples",
                minimum=5,
                maximum=SUPERATOM_RESOURCE_POLICY["max_stability_base_samples"],
            )
            proposed = (
                samples,
                min(200_000, 8 * (samples - 1) + 1),
                min(200_000, 32 * (samples - 1) + 1),
            )
            default_budgets = tuple(dict.fromkeys(proposed))
            budgets = _sequence_budget(
                p.get("sample_budgets", list(default_budgets)),
                f"{label}.parameters.sample_budgets",
                minimum_items=2,
                maximum_items=SUPERATOM_RESOURCE_POLICY["max_stability_budgets"],
                minimum_value=samples,
                maximum_value=20_000,
            )
            cost = sum(budgets)
            if cost > SUPERATOM_RESOURCE_POLICY["max_stability_total_samples"]:
                raise EngineError(
                    f"Superatom {label}.parameters.sample_budgets exceed QALC's "
                    "total stability-scan budget."
                )
            limits.update({"samples": samples, "sample_budgets": list(budgets)})

        elif operation == "contour_count":
            resolutions = _sequence_budget(
                p.get("contour_resolutions", [32, 64, 128, 256]),
                f"{label}.parameters.contour_resolutions",
                minimum_items=2,
                maximum_items=SUPERATOM_RESOURCE_POLICY["max_contour_resolutions"],
                minimum_value=8,
                maximum_value=SUPERATOM_RESOURCE_POLICY["max_contour_points_per_side"],
            )
            total_points = 4 * sum(resolutions)
            if total_points > SUPERATOM_RESOURCE_POLICY["max_contour_total_points"]:
                raise EngineError(
                    f"Superatom {label}.parameters.contour_resolutions exceed QALC's "
                    "total contour-point budget."
                )
            cost = total_points
            limits.update({
                "contour_resolutions": list(resolutions),
                "total_contour_points": total_points,
            })

        work_units += cost
        if work_units > SUPERATOM_RESOURCE_POLICY["max_total_work_units"]:
            raise EngineError(
                "Superatom study exceeds QALC's aggregate work budget "
                f"({SUPERATOM_RESOURCE_POLICY['max_total_work_units']} units)."
            )
        limits["estimated_work_units"] = cost
        effective_limits.append(limits)

    return {
        "calculation_count": len(calculations),
        "estimated_work_units": work_units,
        "calculation_limits": effective_limits,
    }


def run_superatom(config: Mapping[str, Any]) -> dict[str, Any]:
    """Execute the native Superatom workflow and wrap it without altering its report."""
    # Reject malformed or over-budget requests before optional-runtime checks
    # and before importing or allocating any native numerical solver state.
    workload = validate_superatom_workload(config)
    runtime = superatom_dependency_status()
    if not runtime["available"]:
        missing = ", ".join(runtime["missing_requirements"])
        raise EngineError(
            "Superatom TI engine requirements are not met "
            f"({missing}). Install the optional engine dependencies with "
            f"{runtime['install_hint']}."
        )

    from .superatom_ti.workflow import execute_config

    try:
        native_report = execute_config(config)
    except (TypeError, ValueError, FloatingPointError, OverflowError) as exc:
        raise EngineError(f"Superatom configuration or numerical execution failed: {exc}") from exc
    except Exception as exc:
        raise EngineError(
            f"Superatom execution failed with {type(exc).__name__}."
        ) from exc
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
        },
        "interpretation": {
            "native_report_preserved": True,
            "automatic_unit_conversion_performed": False,
            "numerical_results_automatically_certified": False,
            "resource_policy_applied": True,
            "resource_estimate": workload,
            "note": (
                "Superatom native model, units, basis ordering, discretization, "
                "and scientific warnings are preserved in native_result.report. "
                "QALC applies adapter-level study, grid, and aggregate work limits."
            ),
        },
    }
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise EngineError(f"Superatom engine produced a non-strict-JSON result: {exc}") from exc
    return result
