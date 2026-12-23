"""Typed scientific artifacts for QALC research workflows.

Artifacts are strict JSON records with explicit scientific context. They are
not implicit converters: a valid artifact records its own units, basis,
normalization, boundary conditions, and provenance where relevant.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from typing import Any

ARTIFACT_SCHEMA = "qalc.scientific-artifact"
ARTIFACT_SCHEMA_VERSION = 1
ARTIFACT_TYPES = (
    "qalc.hamiltonian.matrix",
    "qalc.eigensystem",
    "qalc.spectrum",
    "qalc.observable-series",
    "qalc.wavefunction-state",
    "superatom.radial-eigensystem",
    "qalc.validation-report",
    "furqan.pde-run-diagnostics",
)

_ARTIFACT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CONTEXT_FIELDS = {
    "units", "basis", "normalization", "boundary_conditions",
    "conventions", "validation",
}
_PROVENANCE_FIELDS = {
    "source_config_sha256", "source_result_sha256",
    "parent_artifact_ids", "notes",
}


class ArtifactValidationError(ValueError):
    """Raised when an artifact violates its schema or scientific contract."""


def _assert_json_value(value: Any, label: str = "artifact") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ArtifactValidationError(f"{label} object keys must be strings")
            _assert_json_value(item, f"{label}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_json_value(item, f"{label}[{index}]")
        return
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float) and math.isfinite(value):
        return
    raise ArtifactValidationError(
        f"{label} contains a non-JSON value or non-finite number ({type(value).__name__})"
    )


def _canonical_json(value: Any) -> str:
    _assert_json_value(value)
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError(
            f"artifact must contain strict JSON-compatible values: {exc}"
        ) from exc


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ArtifactValidationError(f"{label} must be a JSON object")
    return dict(value)


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ArtifactValidationError(f"{label} must be a non-empty string")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ArtifactValidationError(f"{label} must be a finite JSON number")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ArtifactValidationError(
            f"{label} must be a finite JSON number"
        ) from exc
    if not math.isfinite(number):
        raise ArtifactValidationError(f"{label} must be a finite JSON number")
    return number


def _complex(value: Any, label: str) -> complex:
    if isinstance(value, Mapping):
        if set(value) != {"real", "imag"}:
            raise ArtifactValidationError(
                f"{label} complex values must contain exactly 'real' and 'imag'"
            )
        return complex(
            _number(value["real"], f"{label}.real"),
            _number(value["imag"], f"{label}.imag"),
        )
    return complex(_number(value, label), 0.0)


def _number_array(value: Any, label: str, *, allow_complex: bool = False) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ArtifactValidationError(f"{label} must be a non-empty array")
    if allow_complex:
        return [_complex(item, f"{label}[{index}]") for index, item in enumerate(value)]
    return [_number(item, f"{label}[{index}]") for index, item in enumerate(value)]


def _only_keys(
    payload: dict[str, Any], allowed: set[str], required: set[str], label: str = "payload"
) -> None:
    missing = sorted(required - set(payload))
    unknown = sorted(set(payload) - allowed)
    if missing:
        raise ArtifactValidationError(f"{label} is missing required fields: {', '.join(missing)}")
    if unknown:
        raise ArtifactValidationError(f"{label} contains unsupported fields: {', '.join(unknown)}")


def _unit(context: dict[str, Any], dimension: str, artifact_type: str) -> None:
    units = context.get("units")
    if not isinstance(units, Mapping):
        raise ArtifactValidationError(
            f"{artifact_type} requires scientific_context.units.{dimension}"
        )
    _text(units.get(dimension), f"scientific_context.units.{dimension}")


def _basis_ordering(context: dict[str, Any], artifact_type: str) -> None:
    basis = context.get("basis")
    if not isinstance(basis, Mapping):
        raise ArtifactValidationError(
            f"{artifact_type} requires scientific_context.basis.ordering"
        )
    _text(basis.get("ordering"), "scientific_context.basis.ordering")


def _validate_matrix(context: dict[str, Any], payload: dict[str, Any]) -> None:
    artifact_type = "qalc.hamiltonian.matrix"
    _only_keys(
        payload,
        {"representation", "matrix_kind", "shape", "hermitian", "hermitian_tolerance", "values"},
        {"representation", "matrix_kind", "shape", "hermitian", "values"},
    )
    if payload.get("representation") != "dense-row-major":
        raise ArtifactValidationError(
            f"{artifact_type} v1 currently supports representation='dense-row-major'"
        )
    kind = payload.get("matrix_kind")
    if kind not in {"hamiltonian", "overlap"}:
        raise ArtifactValidationError("matrix_kind must be 'hamiltonian' or 'overlap'")
    _unit(context, "energy" if kind == "hamiltonian" else "matrix", artifact_type)
    _basis_ordering(context, artifact_type)
    if kind == "hamiltonian":
        normalization = _object(
            context.get("normalization"),
            "Hamiltonian scientific_context.normalization",
        )
        _text(
            normalization.get("convention"),
            "Hamiltonian scientific_context.normalization.convention",
        )
    shape = payload.get("shape")
    values = payload.get("values")
    if (
        not isinstance(shape, list) or len(shape) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in shape)
        or shape[0] != shape[1]
    ):
        raise ArtifactValidationError("matrix shape must be a positive square [n, n]")
    if not isinstance(values, list) or len(values) != shape[0]:
        raise ArtifactValidationError("matrix values row count does not match shape")
    matrix: list[list[complex]] = []
    for row_index, row in enumerate(values):
        if not isinstance(row, list) or len(row) != shape[1]:
            raise ArtifactValidationError(
                f"matrix values row {row_index} does not match shape"
            )
        matrix.append([
            _complex(item, f"payload.values[{row_index}][{column_index}]")
            for column_index, item in enumerate(row)
        ])
    hermitian = payload.get("hermitian")
    if not isinstance(hermitian, bool):
        raise ArtifactValidationError("payload.hermitian must be a boolean")
    if hermitian:
        tolerance = _number(payload.get("hermitian_tolerance", 1e-10), "hermitian_tolerance")
        if tolerance < 0:
            raise ArtifactValidationError("hermitian_tolerance must be non-negative")
        for i in range(shape[0]):
            for j in range(shape[1]):
                if abs(matrix[i][j] - matrix[j][i].conjugate()) > tolerance:
                    raise ArtifactValidationError(
                        f"matrix is not Hermitian within tolerance at ({i}, {j})"
                    )


def _validate_eigensystem(context: dict[str, Any], payload: dict[str, Any]) -> None:
    artifact_type = "qalc.eigensystem"
    _only_keys(payload, {"eigenvalues", "eigenvectors"}, {"eigenvalues", "eigenvectors"})
    _unit(context, "energy", artifact_type)
    _basis_ordering(context, artifact_type)
    normalization = _object(
        context.get("normalization"), "scientific_context.normalization"
    )
    convention = _text(
        normalization.get("convention"),
        "scientific_context.normalization.convention",
    )
    eigenvalues = _number_array(payload.get("eigenvalues"), "payload.eigenvalues")
    eigenvectors = payload.get("eigenvectors")
    if not isinstance(eigenvectors, list) or len(eigenvectors) != len(eigenvalues):
        raise ArtifactValidationError(
            "eigenvectors must contain one state-major vector per eigenvalue"
        )
    dimensions = set()
    for index, vector in enumerate(eigenvectors):
        parsed = _number_array(vector, f"payload.eigenvectors[{index}]", allow_complex=True)
        dimensions.add(len(parsed))
    if len(dimensions) != 1:
        raise ArtifactValidationError("all eigenvectors must have the same basis dimension")
    vector_dimension = next(iter(dimensions))
    basis = _object(context.get("basis"), "scientific_context.basis")
    if "dimension" in basis and basis["dimension"] != vector_dimension:
        raise ArtifactValidationError(
            "eigenvector dimension does not match scientific_context.basis.dimension"
        )
    if convention == "euclidean_l2":
        norm_tolerance = _number(
            normalization.get("consistency_tolerance", 1e-8),
            "scientific_context.normalization.consistency_tolerance",
        )
        if norm_tolerance < 0:
            raise ArtifactValidationError("eigensystem normalization tolerance must be non-negative")
        for index, vector in enumerate(eigenvectors):
            norm = sum(abs(_complex(item, f"eigenvector[{index}]")) ** 2 for item in vector)
            if abs(norm - 1.0) > norm_tolerance:
                raise ArtifactValidationError(
                    f"eigenvector {index} is not Euclidean-normalized within tolerance"
                )


def _validate_wavefunction_state(
    context: dict[str, Any], payload: dict[str, Any]
) -> None:
    artifact_type = "qalc.wavefunction-state"
    _only_keys(
        payload,
        {"time", "amplitudes", "norm", "energy_expectation", "energy_variance", "is_stable"},
        {"time", "amplitudes", "norm", "energy_expectation", "energy_variance", "is_stable"},
    )
    _unit(context, "energy", artifact_type)
    _unit(context, "time", artifact_type)
    _unit(context, "amplitude", artifact_type)
    _basis_ordering(context, artifact_type)
    basis = _object(context.get("basis"), "scientific_context.basis")
    dimension = basis.get("dimension")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ArtifactValidationError(
            "wavefunction scientific_context.basis.dimension must be a positive integer"
        )
    normalization = _object(
        context.get("normalization"), "scientific_context.normalization"
    )
    _text(normalization.get("convention"), "scientific_context.normalization.convention")
    tolerance = _number(
        normalization.get("consistency_tolerance"),
        "scientific_context.normalization.consistency_tolerance",
    )
    if tolerance < 0:
        raise ArtifactValidationError("normalization consistency_tolerance must be non-negative")

    amplitudes = _number_array(
        payload.get("amplitudes"), "payload.amplitudes", allow_complex=True
    )
    if len(amplitudes) != dimension:
        raise ArtifactValidationError(
            "wavefunction amplitude count does not match basis dimension"
        )
    recorded_norm = _number(payload.get("norm"), "payload.norm")
    if recorded_norm <= 0:
        raise ArtifactValidationError("wavefunction norm must be positive")
    calculated_norm = sum(abs(value) ** 2 for value in amplitudes)
    if abs(calculated_norm - recorded_norm) > tolerance * max(1.0, abs(recorded_norm)):
        raise ArtifactValidationError(
            "wavefunction norm does not match the supplied complex amplitudes"
        )
    _number(payload.get("time"), "payload.time")
    _number(payload.get("energy_expectation"), "payload.energy_expectation")
    variance = _number(payload.get("energy_variance"), "payload.energy_variance")
    if variance < 0:
        raise ArtifactValidationError("wavefunction energy_variance must be non-negative")
    if not isinstance(payload.get("is_stable"), bool):
        raise ArtifactValidationError("payload.is_stable must be a boolean")


def _validate_radial_eigensystem(
    context: dict[str, Any], payload: dict[str, Any]
) -> None:
    artifact_type = "superatom.radial-eigensystem"
    _only_keys(payload, {"radial_grid", "energies", "states"}, {"radial_grid", "energies", "states"})
    _unit(context, "energy", artifact_type)
    _unit(context, "length", artifact_type)
    _basis_ordering(context, artifact_type)
    normalization = _object(
        context.get("normalization"), "scientific_context.normalization"
    )
    _text(normalization.get("convention"), "scientific_context.normalization.convention")
    boundary = _object(
        context.get("boundary_conditions"),
        "scientific_context.boundary_conditions",
    )
    if not boundary:
        raise ArtifactValidationError(
            "radial eigensystems require explicit boundary-condition metadata"
        )
    grid = _number_array(payload.get("radial_grid"), "payload.radial_grid")
    if any(value < 0 for value in grid):
        raise ArtifactValidationError("radial_grid values must be non-negative")
    if any(right <= left for left, right in zip(grid, grid[1:])):
        raise ArtifactValidationError("radial_grid must be strictly increasing")
    energies = _number_array(payload.get("energies"), "payload.energies")
    states = payload.get("states")
    if not isinstance(states, list) or len(states) != len(energies):
        raise ArtifactValidationError("states must contain one radial state per energy")
    for state_index, state_value in enumerate(states):
        state = _object(state_value, f"payload.states[{state_index}]")
        for component in ("component_a", "component_b"):
            values = _number_array(
                state.get(component), f"payload.states[{state_index}].{component}"
            )
            if len(values) != len(grid):
                raise ArtifactValidationError(
                    f"state {state_index} {component} length does not match radial_grid"
                )


def _validate_spectrum(context: dict[str, Any], payload: dict[str, Any]) -> None:
    _only_keys(payload, {"energy_values"}, {"energy_values"})
    _unit(context, "energy", "qalc.spectrum")
    _number_array(payload.get("energy_values"), "payload.energy_values")


def _validate_observable_series(
    context: dict[str, Any], payload: dict[str, Any]
) -> None:
    _only_keys(payload, {"quantity", "x_values", "y_values"}, {"quantity", "x_values", "y_values"})
    _text(payload.get("quantity"), "payload.quantity")
    _unit(context, "x", "qalc.observable-series")
    _unit(context, "y", "qalc.observable-series")
    x_values = _number_array(payload.get("x_values"), "payload.x_values")
    y_values = _number_array(payload.get("y_values"), "payload.y_values")
    if len(x_values) != len(y_values):
        raise ArtifactValidationError("x_values and y_values must have equal lengths")


def _validate_validation_report(payload: dict[str, Any]) -> None:
    _only_keys(payload, {"status", "checks"}, {"status", "checks"})
    report_status = payload.get("status")
    if not isinstance(report_status, str) or report_status not in {"passed", "failed", "indeterminate"}:
        raise ArtifactValidationError(
            "validation report status must be passed, failed, or indeterminate"
        )
    checks = payload.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ArtifactValidationError("validation report checks must be a non-empty array")
    statuses = []
    for index, value in enumerate(checks):
        check = _object(value, f"payload.checks[{index}]")
        _text(check.get("name"), f"payload.checks[{index}].name")
        check_status = check.get("status")
        if not isinstance(check_status, str) or check_status not in {
            "passed", "failed", "indeterminate", "not_run"
        }:
            raise ArtifactValidationError(
                f"payload.checks[{index}].status is not a supported validation status"
            )
        statuses.append(check_status)

    # A summary must never overstate the evidence in its individual checks.
    if "failed" in statuses:
        expected = "failed"
    elif any(status in {"indeterminate", "not_run"} for status in statuses):
        expected = "indeterminate"
    else:
        expected = "passed"
    if report_status != expected:
        raise ArtifactValidationError(
            f"validation report status {report_status!r} conflicts with check outcomes; "
            f"expected {expected!r}"
        )


def _validate_furqan_pde_run_diagnostics(
    context: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    """Validate a scalar diagnostic summary without implying a full PDE field snapshot."""
    allowed = {
        "solver_name", "execution_status", "completed", "halted_reason",
        "final_time", "n_steps", "final_state_summary",
        "final_state_min_summary", "verification",
        "verification_history_min_residual",
        "verification_history_max_residual", "analytic_error", "stability_log",
    }
    _only_keys(payload, allowed, allowed, "Furqan diagnostic payload")
    _unit(context, "time", "furqan.pde-run-diagnostics")
    _unit(context, "velocity", "furqan.pde-run-diagnostics")

    solver_name = _text(payload.get("solver_name"), "payload.solver_name")
    if solver_name not in {"navier_stokes", "reaction_diffusion"}:
        raise ArtifactValidationError("payload.solver_name is not a supported Furqan solver")
    execution_status = payload.get("execution_status")
    completed = payload.get("completed")
    if not isinstance(completed, bool):
        raise ArtifactValidationError("payload.completed must be a boolean")
    halted_reason = payload.get("halted_reason")
    if completed:
        if execution_status != "succeeded" or halted_reason is not None:
            raise ArtifactValidationError(
                "completed Furqan diagnostics must have execution_status='succeeded' and no halt reason"
            )
    elif (
        execution_status != "halted"
        or not isinstance(halted_reason, str)
        or not halted_reason.strip()
    ):
        raise ArtifactValidationError(
            "halted Furqan diagnostics must preserve execution_status='halted' and a halt reason"
        )

    final_time = payload.get("final_time")
    if final_time is not None:
        final_time = _number(final_time, "payload.final_time")
        if final_time < 0:
            raise ArtifactValidationError("payload.final_time must be non-negative")
    elif completed:
        raise ArtifactValidationError("a completed Furqan run must have a finite final_time")

    n_steps = payload.get("n_steps")
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 0:
        raise ArtifactValidationError("payload.n_steps must be a non-negative integer")

    def validate_summary(value: Any, label: str, *, nonnegative: bool) -> set[str]:
        summary = _object(value, label)
        if not summary:
            raise ArtifactValidationError(f"{label} must contain at least one field")
        for name, item in summary.items():
            _text(name, f"{label} field name")
            if item is not None:
                number = _number(item, f"{label}.{name}")
                if nonnegative and number < 0:
                    raise ArtifactValidationError(f"{label}.{name} must be non-negative")
        return set(summary)

    summary_fields = validate_summary(
        payload.get("final_state_summary"),
        "payload.final_state_summary",
        nonnegative=True,
    )
    minimum_fields = validate_summary(
        payload.get("final_state_min_summary"),
        "payload.final_state_min_summary",
        nonnegative=False,
    )
    if summary_fields != minimum_fields:
        raise ArtifactValidationError(
            "final-state maximum and minimum summaries must contain the same fields"
        )

    verification = _object(payload.get("verification"), "payload.verification")
    if verification:
        is_valid = verification.get("is_valid")
        if not isinstance(is_valid, bool):
            raise ArtifactValidationError("payload.verification.is_valid must be a boolean")
        if "max_residual" in verification:
            residual = _number(
                verification["max_residual"], "payload.verification.max_residual"
            )
            if residual < 0:
                raise ArtifactValidationError(
                    "payload.verification.max_residual must be non-negative"
                )
        if "laws_checked" in verification:
            laws = verification["laws_checked"]
            if not isinstance(laws, list) or any(
                not isinstance(law, str) or not law.strip() for law in laws
            ):
                raise ArtifactValidationError(
                    "payload.verification.laws_checked must be an array of non-empty strings"
                )
        if completed and not is_valid:
            raise ArtifactValidationError(
                "a completed Furqan run must preserve a valid native verification record"
            )
    elif completed:
        raise ArtifactValidationError(
            "a completed Furqan run must preserve its native verification record"
        )

    residual_min = _number(
        payload.get("verification_history_min_residual"),
        "payload.verification_history_min_residual",
    )
    residual_max = _number(
        payload.get("verification_history_max_residual"),
        "payload.verification_history_max_residual",
    )
    if residual_min < 0 or residual_max < residual_min:
        raise ArtifactValidationError(
            "Furqan residual-history bounds must be non-negative and ordered"
        )

    analytic_error = payload.get("analytic_error")
    if analytic_error is not None:
        analytic_error = _object(analytic_error, "payload.analytic_error")
        for name, item in analytic_error.items():
            _text(name, "payload.analytic_error field name")
            if item is not None and _number(item, f"payload.analytic_error.{name}") < 0:
                raise ArtifactValidationError(
                    f"payload.analytic_error.{name} must be non-negative"
                )

    stability_log = payload.get("stability_log")
    if not isinstance(stability_log, list) or len(stability_log) > 50:
        raise ArtifactValidationError(
            "payload.stability_log must be an array containing at most 50 native entries"
        )
    previous_time: float | None = None
    for index, entry_value in enumerate(stability_log):
        label = f"payload.stability_log[{index}]"
        entry = _object(entry_value, label)
        _only_keys(
            entry,
            {"time", "dt", "max_velocity", "cfl_limit_dt", "action"},
            {"time", "dt", "max_velocity", "cfl_limit_dt", "action"},
            label,
        )
        action = entry.get("action")
        if not isinstance(action, str) or action not in {"accept", "reduce_dt", "halt"}:
            raise ArtifactValidationError(f"{label}.action is unsupported")
        current_time = entry.get("time")
        if current_time is not None:
            current_time = _number(current_time, f"{label}.time")
            if current_time < 0 or (
                previous_time is not None and current_time < previous_time
            ):
                raise ArtifactValidationError(
                    "Furqan stability-log times must be non-negative and non-decreasing"
                )
            previous_time = current_time
        for field, minimum in (
            ("dt", 0.0),
            ("max_velocity", 0.0),
            ("cfl_limit_dt", 0.0),
        ):
            value = entry.get(field)
            if value is not None and _number(value, f"{label}.{field}") < minimum:
                raise ArtifactValidationError(
                    f"{label}.{field} must be non-negative when present"
                )


def validate_artifact(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return a strict-JSON copy of one versioned artifact."""
    _assert_json_value(artifact)
    payload = _object(artifact, "artifact")
    allowed = {
        "schema", "schema_version", "artifact_id", "artifact_type",
        "created_at_utc", "producer", "scientific_context", "payload",
        "provenance",
    }
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ArtifactValidationError(
            f"unsupported artifact fields: {', '.join(unknown)}"
        )
    if payload.get("schema") != ARTIFACT_SCHEMA:
        raise ArtifactValidationError(f"schema must be {ARTIFACT_SCHEMA!r}")
    if payload.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ArtifactValidationError(
            f"schema_version must be {ARTIFACT_SCHEMA_VERSION}"
        )
    artifact_id = payload.get("artifact_id")
    if not isinstance(artifact_id, str) or not _ARTIFACT_ID.fullmatch(artifact_id):
        raise ArtifactValidationError("artifact_id must be a valid 1–96 character identifier")
    artifact_type = payload.get("artifact_type")
    if artifact_type not in ARTIFACT_TYPES:
        raise ArtifactValidationError(
            f"unsupported artifact_type {artifact_type!r}; supported: {', '.join(ARTIFACT_TYPES)}"
        )
    created = _text(payload.get("created_at_utc"), "created_at_utc")
    try:
        timestamp = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ArtifactValidationError("created_at_utc must be an ISO 8601 timestamp") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() != timezone.utc.utcoffset(timestamp):
        raise ArtifactValidationError("created_at_utc must use the UTC timezone")

    producer = _object(payload.get("producer"), "producer")
    if set(producer) - {"engine_id", "engine_version"}:
        raise ArtifactValidationError("producer contains unsupported fields")
    _text(producer.get("engine_id"), "producer.engine_id")
    if "engine_version" in producer:
        _text(producer["engine_version"], "producer.engine_version")

    context = _object(payload.get("scientific_context"), "scientific_context")
    context_unknown = sorted(set(context) - _CONTEXT_FIELDS)
    if context_unknown:
        raise ArtifactValidationError(
            f"unsupported scientific_context fields: {', '.join(context_unknown)}"
        )
    for key, value in context.items():
        _object(value, f"scientific_context.{key}")
    data = _object(payload.get("payload"), "payload")

    provenance = _object(payload.get("provenance"), "provenance")
    provenance_unknown = sorted(set(provenance) - _PROVENANCE_FIELDS)
    if provenance_unknown:
        raise ArtifactValidationError(
            f"unsupported provenance fields: {', '.join(provenance_unknown)}"
        )
    for key in ("source_config_sha256", "source_result_sha256"):
        if key in provenance and (
            not isinstance(provenance[key], str) or not _SHA256.fullmatch(provenance[key])
        ):
            raise ArtifactValidationError(f"provenance.{key} must be a lowercase SHA-256 hex digest")
    parents = provenance.get("parent_artifact_ids", [])
    if not isinstance(parents, list) or any(
        not isinstance(item, str) or not _ARTIFACT_ID.fullmatch(item) for item in parents
    ):
        raise ArtifactValidationError("provenance.parent_artifact_ids must be valid artifact IDs")
    if artifact_id in parents:
        raise ArtifactValidationError("an artifact cannot name itself as a parent artifact")
    if not any(key in provenance for key in (
        "source_config_sha256", "source_result_sha256", "parent_artifact_ids"
    )) or (
        not provenance.get("source_config_sha256")
        and not provenance.get("source_result_sha256")
        and not parents
    ):
        raise ArtifactValidationError(
            "provenance must identify a source configuration, source result, or parent artifact"
        )
    if "notes" in provenance and not isinstance(provenance["notes"], str):
        raise ArtifactValidationError("provenance.notes must be a string")

    if artifact_type == "qalc.hamiltonian.matrix":
        _validate_matrix(context, data)
    elif artifact_type == "qalc.eigensystem":
        _validate_eigensystem(context, data)
    elif artifact_type == "qalc.spectrum":
        _validate_spectrum(context, data)
    elif artifact_type == "qalc.observable-series":
        _validate_observable_series(context, data)
    elif artifact_type == "qalc.wavefunction-state":
        _validate_wavefunction_state(context, data)
    elif artifact_type == "superatom.radial-eigensystem":
        _validate_radial_eigensystem(context, data)
    elif artifact_type == "qalc.validation-report":
        _validate_validation_report(data)
    elif artifact_type == "furqan.pde-run-diagnostics":
        if producer.get("engine_id") != "furqan":
            raise ArtifactValidationError(
                "furqan.pde-run-diagnostics producer.engine_id must be 'furqan'"
            )
        _validate_furqan_pde_run_diagnostics(context, data)

    # A final strict serialization pass catches non-JSON values in any metadata
    # fields that are intentionally extensible.
    return json.loads(_canonical_json(payload))


def create_artifact(
    *,
    artifact_id: str,
    artifact_type: str,
    producer: Mapping[str, Any],
    scientific_context: Mapping[str, Any],
    payload: Mapping[str, Any],
    provenance: Mapping[str, Any],
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build and validate an artifact; no units or conventions are inferred."""
    artifact = {
        "schema": ARTIFACT_SCHEMA,
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "artifact_id": artifact_id,
        "artifact_type": artifact_type,
        "created_at_utc": created_at_utc or datetime.now(timezone.utc).isoformat(),
        "producer": dict(producer),
        "scientific_context": dict(scientific_context),
        "payload": dict(payload),
        "provenance": dict(provenance),
    }
    return validate_artifact(artifact)


def artifact_sha256(artifact: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 fingerprint of a validated artifact record."""
    normalized = validate_artifact(artifact)
    return hashlib.sha256(_canonical_json(normalized).encode("utf-8")).hexdigest()



def extract_superatom_radial_eigensystem(
    engine_run_result: Mapping[str, Any],
    calculation_id: str,
    *,
    artifact_id: str | None = None,
) -> dict[str, Any]:
    """Extract one native Superatom finite-difference radial eigensystem.

    This is an explicit, one-way extraction of the solver's native arrays. It
    preserves the native run report separately and does not convert radial
    states into a generic matrix, Hamiltonian or discrete QALC eigensystem.
    """
    calculation_id = _text(calculation_id, "calculation_id")
    envelope = _object(engine_run_result, "engine_run_result")
    _canonical_json(envelope)
    if envelope.get("schema") != "qalc.engine-run-result" or envelope.get("schema_version") != 1:
        raise ArtifactValidationError(
            "engine_run_result must use qalc.engine-run-result schema version 1"
        )
    engine = _object(envelope.get("engine"), "engine_run_result.engine")
    if engine.get("id") != "superatom-ti":
        raise ArtifactValidationError(
            "radial eigensystem extraction requires the superatom-ti engine"
        )
    _text(engine.get("version"), "engine_run_result.engine.version")

    native = _object(envelope.get("native_result"), "engine_run_result.native_result")
    if native.get("schema") != "superatom.run-results" or native.get("schema_version") != 1:
        raise ArtifactValidationError(
            "Superatom radial extraction requires superatom.run-results schema version 1"
        )
    report = _object(native.get("report"), "engine_run_result.native_result.report")
    software = _object(report.get("software"), "native Superatom report.software")
    report_version = _text(software.get("version"), "native Superatom report.software.version")
    if report_version != engine["version"]:
        raise ArtifactValidationError(
            "engine envelope version does not match the native Superatom report version"
        )
    calculations = report.get("calculations")
    if not isinstance(calculations, list):
        raise ArtifactValidationError("Superatom native report calculations must be an array")
    matches = [
        item for item in calculations
        if isinstance(item, Mapping) and item.get("id") == calculation_id
    ]
    if len(matches) != 1:
        raise ArtifactValidationError(
            f"expected exactly one Superatom calculation with id {calculation_id!r}"
        )
    calculation = _object(matches[0], f"calculation {calculation_id!r}")
    if calculation.get("operation") != "fd_eigensystem":
        raise ArtifactValidationError(
            f"calculation {calculation_id!r} is not an fd_eigensystem calculation"
        )
    if calculation.get("execution_status") != "completed":
        raise ArtifactValidationError(
            f"calculation {calculation_id!r} did not complete successfully"
        )
    data = _object(calculation.get("result"), f"calculation {calculation_id!r}.result")
    if data.get("method") != "independent_radial_finite_difference_eigensystem":
        raise ArtifactValidationError(
            "native calculation result is not the supported radial finite-difference eigensystem"
        )
    if data.get("status") != "states_found":
        raise ArtifactValidationError(
            "native radial calculation contains no states; no eigensystem artifact can be created"
        )

    model = _object(calculation.get("model"), f"calculation {calculation_id!r}.model")
    units = _object(model.get("units"), f"calculation {calculation_id!r}.model.units")
    energy_unit = _text(units.get("energy"), "calculation.model.units.energy")
    length_unit = _text(units.get("length"), "calculation.model.units.length")
    grid = _object(data.get("grid"), "native radial result.grid")
    basis = _object(data.get("basis"), "native radial result.basis")
    sector = _object(data.get("sector"), "native radial result.sector")
    _text(grid.get("boundary_condition"), "native radial result.grid.boundary_condition")
    _text(basis.get("ordering"), "native radial result.basis.ordering")
    normalization = _text(basis.get("normalization"), "native radial result.basis.normalization")

    provenance = _object(report.get("provenance"), "native Superatom report.provenance")
    source_config_sha256 = provenance.get("config_sha256")
    if not isinstance(source_config_sha256, str) or not _SHA256.fullmatch(source_config_sha256):
        raise ArtifactValidationError(
            "native Superatom report must include its source configuration SHA-256"
        )
    envelope_provenance = _object(
        envelope.get("provenance"), "engine_run_result.provenance"
    )
    envelope_config_sha256 = envelope_provenance.get("configuration_sha256")
    if envelope_config_sha256 != source_config_sha256:
        raise ArtifactValidationError(
            "engine envelope configuration fingerprint does not match the native report"
        )
    input_configuration = provenance.get("input_configuration")
    if not isinstance(input_configuration, Mapping):
        raise ArtifactValidationError(
            "native Superatom report must preserve its normalized input configuration"
        )
    input_calculations = input_configuration.get("calculations")
    if not isinstance(input_calculations, list):
        raise ArtifactValidationError(
            "native Superatom input must preserve its calculation list"
        )
    matching_inputs = [
        item for item in input_calculations
        if isinstance(item, Mapping) and item.get("id") == calculation_id
    ]
    if len(matching_inputs) != 1 or matching_inputs[0].get("operation") != "fd_eigensystem":
        raise ArtifactValidationError(
            "selected native calculation is not backed by exactly one matching fd_eigensystem input"
        )
    try:
        canonical_input = json.dumps(
            input_configuration, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError(
            f"native Superatom input configuration is not strict JSON: {exc}"
        ) from exc
    calculated_config_sha256 = hashlib.sha256(
        canonical_input.encode("utf-8")
    ).hexdigest()
    if calculated_config_sha256 != source_config_sha256:
        raise ArtifactValidationError(
            "native Superatom configuration fingerprint does not match its preserved input"
        )
    timestamp = _text(
        provenance.get("executed_at_utc"),
        "native Superatom report.provenance.executed_at_utc",
    )
    source_result_sha256 = hashlib.sha256(
        _canonical_json(envelope).encode("utf-8")
    ).hexdigest()
    stable_id = artifact_id
    if stable_id is None:
        suffix = hashlib.sha256(
            f"{source_result_sha256}:{calculation_id}".encode("utf-8")
        ).hexdigest()[:24]
        stable_id = f"superatom-{suffix}-radial"

    return create_artifact(
        artifact_id=stable_id,
        artifact_type="superatom.radial-eigensystem",
        producer={
            "engine_id": "superatom-ti",
            "engine_version": engine["version"],
        },
        scientific_context={
            "units": {
                "energy": energy_unit,
                "length": length_unit,
                "radial_component": basis.get("component_units", "not specified by source"),
            },
            "basis": {
                "ordering": basis["ordering"],
                "radial_grid": basis.get("radial_grid", ""),
                "degeneracy_note": basis.get("degeneracy_note", ""),
                "global_sign": basis.get("global_sign", ""),
            },
            "normalization": {"convention": normalization},
            "boundary_conditions": {"outer": grid["boundary_condition"]},
            "conventions": {
                "sector": sector,
                "radius": data.get("radius"),
                "energy_window": data.get("energy_window"),
                "model": model.get("parameters"),
                "dimensionless_model_parameters": model.get("dimensionless"),
            },
            "validation": {
                "source_status": data.get("status"),
                "source_warning": data.get("warning", ""),
            },
        },
        payload={
            "radial_grid": data.get("radial_grid"),
            "energies": data.get("energies"),
            "states": data.get("states"),
        },
        provenance={
            "source_config_sha256": source_config_sha256,
            "source_result_sha256": source_result_sha256,
            "notes": (
                f"Extracted without numerical transformation from Superatom "
                f"calculation {calculation_id!r}; the native result remains "
                "available in the original engine-run envelope."
            ),
        },
        created_at_utc=timestamp,
    )



def extract_furqan_pde_run_diagnostics(
    engine_run_result: Mapping[str, Any],
    *,
    artifact_id: str | None = None,
) -> dict[str, Any]:
    """Extract scalar PDE run diagnostics from a native Furqan result envelope.

    The record contains summaries and up to the native report's final 50
    stability-log entries. It is not a spatial field snapshot and does not
    reconstruct or invent field values. The complete native report remains
    available in the original engine result.
    """
    envelope = _object(engine_run_result, "engine_run_result")
    _canonical_json(envelope)
    if (
        envelope.get("schema") != "qalc.engine-run-result"
        or envelope.get("schema_version") != 1
    ):
        raise ArtifactValidationError(
            "engine_run_result must use qalc.engine-run-result schema version 1"
        )
    engine = _object(envelope.get("engine"), "engine_run_result.engine")
    if engine.get("id") != "furqan":
        raise ArtifactValidationError(
            "Furqan diagnostics extraction requires the furqan engine"
        )
    engine_version = _text(engine.get("version"), "engine_run_result.engine.version")

    native = _object(envelope.get("native_result"), "engine_run_result.native_result")
    if native.get("schema") != "furqan.experiment-report" or native.get("schema_version") != 1:
        raise ArtifactValidationError(
            "Furqan diagnostics extraction requires furqan.experiment-report schema version 1"
        )
    report = _object(native.get("report"), "engine_run_result.native_result.report")
    provenance = _object(envelope.get("provenance"), "engine_run_result.provenance")
    config_hash = provenance.get("configuration_sha256")
    if not isinstance(config_hash, str) or not _SHA256.fullmatch(config_hash):
        raise ArtifactValidationError(
            "Furqan engine result must include its source configuration SHA-256"
        )
    input_config = _object(
        provenance.get("input_configuration"),
        "engine_run_result.provenance.input_configuration",
    )
    calculated_config_hash = hashlib.sha256(
        _canonical_json(input_config).encode("utf-8")
    ).hexdigest()
    if calculated_config_hash != config_hash:
        raise ArtifactValidationError(
            "Furqan configuration fingerprint does not match its preserved input"
        )

    solver_name = input_config.get("solver_name")
    if not isinstance(solver_name, str) or solver_name not in {"navier_stokes", "reaction_diffusion"}:
        raise ArtifactValidationError(
            "Furqan input configuration does not identify a supported solver"
        )
    if report.get("solver_name") != solver_name:
        raise ArtifactValidationError(
            "Furqan native report solver does not match its preserved input configuration"
        )
    completed = report.get("completed")
    if not isinstance(completed, bool):
        raise ArtifactValidationError("Furqan native report.completed must be a boolean")
    execution_status = envelope.get("execution_status")
    halted_reason = envelope.get("halted_reason")
    if completed:
        if execution_status != "succeeded" or halted_reason is not None:
            raise ArtifactValidationError(
                "Furqan envelope execution status conflicts with its completed native report"
            )
    elif execution_status != "halted" or (
        not isinstance(halted_reason, str) or not halted_reason.strip()
    ):
        raise ArtifactValidationError(
            "Furqan envelope must preserve a halt status and reason for incomplete native reports"
        )
    if report.get("halted_reason") != halted_reason:
        raise ArtifactValidationError(
            "Furqan envelope halt reason does not match the native report"
        )

    params = _object(input_config.get("params"), "Furqan input configuration.params")
    nx, ny = params.get("nx"), params.get("ny")
    if (
        isinstance(nx, bool) or not isinstance(nx, int)
        or isinstance(ny, bool) or not isinstance(ny, int)
        or nx < 1 or ny < 1
    ):
        raise ArtifactValidationError(
            "Furqan input configuration must preserve positive grid dimensions"
        )
    domain = {
        "Lx": _number(params.get("Lx"), "Furqan input configuration.params.Lx"),
        "Ly": _number(params.get("Ly"), "Furqan input configuration.params.Ly"),
    }
    if domain["Lx"] <= 0 or domain["Ly"] <= 0:
        raise ArtifactValidationError("Furqan domain lengths must be positive")

    required_report_fields = {
        "final_time", "n_steps", "final_state_summary", "final_state_min_summary",
        "verification", "verification_history_min_residual",
        "verification_history_max_residual", "analytic_error", "stability_log",
    }
    missing_report_fields = sorted(required_report_fields - set(report))
    if missing_report_fields:
        raise ArtifactValidationError(
            "Furqan native report is missing required diagnostic fields: "
            + ", ".join(missing_report_fields)
        )
    timestamp = _text(
        provenance.get("executed_at_utc"),
        "engine_run_result.provenance.executed_at_utc",
    )
    source_result_sha256 = hashlib.sha256(
        _canonical_json(envelope).encode("utf-8")
    ).hexdigest()
    if artifact_id is None:
        suffix = hashlib.sha256(source_result_sha256.encode("utf-8")).hexdigest()[:24]
        artifact_id = f"furqan-{suffix}-pde-diagnostics"

    physics_parameters = {
        key: value for key, value in params.items()
        if key not in {"nx", "ny", "Lx", "Ly"}
    }
    return create_artifact(
        artifact_id=artifact_id,
        artifact_type="furqan.pde-run-diagnostics",
        producer={"engine_id": "furqan", "engine_version": engine_version},
        scientific_context={
            "units": {
                "time": "native user-defined model time units; not standardized by QALC",
                "velocity": "native user-defined model length/time units; not standardized by QALC",
            },
            "boundary_conditions": {
                "spatial": "periodic in x and y",
            },
            "conventions": {
                "solver_name": solver_name,
                "grid": {"nx": nx, "ny": ny},
                "domain_lengths": domain,
                "physics_parameters": physics_parameters,
                "summary_definition": {
                    "final_state_summary": "maximum absolute value per native field",
                    "final_state_min_summary": "minimum value per native field",
                },
            },
            "validation": {
                "verification_source": "native plugin-supplied residual callbacks",
                "numerical_results_automatically_certified": False,
                "note": (
                    "This artifact contains scalar summaries and stability diagnostics, "
                    "not spatial field arrays or a proof of PDE correctness."
                ),
            },
        },
        payload={
            "solver_name": solver_name,
            "execution_status": execution_status,
            "completed": completed,
            "halted_reason": halted_reason,
            "final_time": report.get("final_time"),
            "n_steps": report.get("n_steps"),
            "final_state_summary": report.get("final_state_summary"),
            "final_state_min_summary": report.get("final_state_min_summary"),
            "verification": report.get("verification"),
            "verification_history_min_residual": report.get(
                "verification_history_min_residual"
            ),
            "verification_history_max_residual": report.get(
                "verification_history_max_residual"
            ),
            "analytic_error": report.get("analytic_error"),
            "stability_log": report.get("stability_log"),
        },
        provenance={
            "source_config_sha256": config_hash,
            "source_result_sha256": source_result_sha256,
            "notes": (
                "Derived from the native Furqan report. This typed record preserves "
                "scalar diagnostics only; the complete native report remains authoritative."
            ),
        },
        created_at_utc=timestamp,
    )


def extract_qalc_core_validation_report(
    engine_run_result: Mapping[str, Any],
    *,
    artifact_id: str | None = None,
) -> dict[str, Any]:
    """Extract a scoped validation report from a completed QALC Core run.

    A passed artifact means only that the requested propagation completed and
    its configured numerical sentinels did not halt it. It is not a claim of
    physical validation, grid/basis convergence or agreement with experiment.
    """
    envelope = _object(engine_run_result, "engine_run_result")
    _canonical_json(envelope)
    if envelope.get("schema") != "qalc.engine-run-result" or envelope.get("schema_version") != 1:
        raise ArtifactValidationError(
            "engine_run_result must use qalc.engine-run-result schema version 1"
        )
    engine = _object(envelope.get("engine"), "engine_run_result.engine")
    if engine.get("id") != "qalc-core":
        raise ArtifactValidationError(
            "QALC Core validation extraction requires the qalc-core engine"
        )
    engine_version = _text(engine.get("version"), "engine_run_result.engine.version")
    native = _object(envelope.get("native_result"), "engine_run_result.native_result")
    if native.get("schema") != "qalc-core.simulation-result" or native.get("schema_version") != 1:
        raise ArtifactValidationError(
            "QALC Core validation extraction requires qalc-core.simulation-result schema version 1"
        )
    report = _object(native.get("report"), "engine_run_result.native_result.report")
    if report.get("completed") is not True:
        raise ArtifactValidationError(
            "QALC Core validation report requires a completed simulation; halted runs are not passed"
        )
    maximum_symbolic_residuals_raw = _object(
        report.get("max_residuals"), "native QALC Core report.max_residuals"
    )
    if not maximum_symbolic_residuals_raw:
        raise ArtifactValidationError(
            "native QALC Core report must include maximum symbolic-law residuals"
        )
    maximum_symbolic_residuals = {
        _text(name, "maximum symbolic residual name"): _number(
            value, f"maximum symbolic residual {name!r}"
        )
        for name, value in maximum_symbolic_residuals_raw.items()
    }

    provenance = _object(
        envelope.get("provenance"), "engine_run_result.provenance"
    )
    source_config_sha256 = provenance.get("configuration_sha256")
    if not isinstance(source_config_sha256, str) or not _SHA256.fullmatch(source_config_sha256):
        raise ArtifactValidationError(
            "QALC Core engine result must include its source configuration SHA-256"
        )
    input_configuration = provenance.get("input_configuration")
    if not isinstance(input_configuration, Mapping):
        raise ArtifactValidationError(
            "QALC Core engine result must preserve its normalized input configuration"
        )
    try:
        canonical_input = json.dumps(
            input_configuration, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError(
            f"QALC Core input configuration is not strict JSON: {exc}"
        ) from exc
    calculated_config_sha256 = hashlib.sha256(
        canonical_input.encode("utf-8")
    ).hexdigest()
    if calculated_config_sha256 != source_config_sha256:
        raise ArtifactValidationError(
            "QALC Core configuration fingerprint does not match its preserved input"
        )

    steps_requested = input_configuration.get("steps")
    if isinstance(steps_requested, bool) or not isinstance(steps_requested, int):
        raise ArtifactValidationError(
            "QALC Core input configuration must preserve an integer step count"
        )
    dt = _number(input_configuration.get("dt"), "QALC Core input configuration dt")
    limits = {
        "norm_tolerance": _number(
            input_configuration.get("norm_tolerance"),
            "QALC Core input configuration norm_tolerance",
        ),
        "relative_energy_tolerance": _number(
            input_configuration.get("relative_energy_tolerance"),
            "QALC Core input configuration relative_energy_tolerance",
        ),
    }
    if steps_requested < 1 or dt <= 0 or any(value < 0 for value in limits.values()):
        raise ArtifactValidationError(
            "QALC Core steps and time step must be positive; sentinel tolerances must be non-negative"
        )
    report_steps = report.get("steps_requested")
    report_dt = report.get("dt")
    if report_steps != steps_requested or report_dt != dt:
        raise ArtifactValidationError(
            "QALC Core input step/time metadata does not match the native report"
        )
    timestamp = _text(
        provenance.get("executed_at_utc"),
        "QALC Core engine result provenance.executed_at_utc",
    )
    source_result_sha256 = hashlib.sha256(
        _canonical_json(envelope).encode("utf-8")
    ).hexdigest()
    if artifact_id is None:
        suffix = hashlib.sha256(
            source_result_sha256.encode("utf-8")
        ).hexdigest()[:24]
        artifact_id = f"qalc-core-{suffix}-validation"

    return create_artifact(
        artifact_id=artifact_id,
        artifact_type="qalc.validation-report",
        producer={"engine_id": "qalc-core", "engine_version": engine_version},
        scientific_context={
            "validation": {
                "scope": (
                    "Requested QALC Core time propagation, configured numerical "
                    "sentinel gates and symbolic-law checks only."
                ),
                "not_claimed": [
                    "independent physical validation",
                    "grid or basis convergence",
                    "experimental agreement",
                ],
                "maximum_symbolic_residuals": maximum_symbolic_residuals,
                "sentinel_limits": limits,
            }
        },
        payload={
            "status": "passed",
            "checks": [
                {
                    "name": "requested-time-propagation-completed",
                    "status": "passed",
                    "steps_requested": steps_requested,
                    "time_step": dt,
                },
                {
                    "name": "configured-numerical-sentinel-gates-not-triggered",
                    "status": "passed",
                    "configured_limits": limits,
                },
                {
                    "name": "symbolic-law-verification",
                    "status": "passed",
                    "maximum_symbolic_residuals": maximum_symbolic_residuals,
                },
            ],
        },
        provenance={
            "source_config_sha256": source_config_sha256,
            "source_result_sha256": source_result_sha256,
            "notes": (
                "A passed status records completion of the QALC Core execution "
                "and its configured sentinel checks only; it is not physical "
                "validation or a convergence certificate."
            ),
        },
        created_at_utc=timestamp,
    )


def _qalc_core_source_context(
    engine_run_result: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, str, str, str]:
    """Validate the common QALC Core envelope and return its source records."""
    envelope = _object(engine_run_result, "engine_run_result")
    _canonical_json(envelope)
    if envelope.get("schema") != "qalc.engine-run-result" or envelope.get("schema_version") != 1:
        raise ArtifactValidationError(
            "engine_run_result must use qalc.engine-run-result schema version 1"
        )
    engine = _object(envelope.get("engine"), "engine_run_result.engine")
    if engine.get("id") != "qalc-core":
        raise ArtifactValidationError("QALC Core extraction requires the qalc-core engine")
    engine_version = _text(engine.get("version"), "engine_run_result.engine.version")
    native = _object(envelope.get("native_result"), "engine_run_result.native_result")
    if native.get("schema") != "qalc-core.simulation-result" or native.get("schema_version") != 1:
        raise ArtifactValidationError(
            "QALC Core extraction requires qalc-core.simulation-result schema version 1"
        )
    report = _object(native.get("report"), "engine_run_result.native_result.report")
    if report.get("completed") is not True:
        raise ArtifactValidationError("QALC Core extraction requires a completed simulation")
    provenance = _object(envelope.get("provenance"), "engine_run_result.provenance")
    source_config_sha256 = provenance.get("configuration_sha256")
    if not isinstance(source_config_sha256, str) or not _SHA256.fullmatch(source_config_sha256):
        raise ArtifactValidationError(
            "QALC Core engine result must include its source configuration SHA-256"
        )
    input_configuration = _object(
        provenance.get("input_configuration"),
        "engine_run_result.provenance.input_configuration",
    )
    try:
        canonical_input = json.dumps(
            input_configuration, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError(
            f"QALC Core input configuration is not strict JSON: {exc}"
        ) from exc
    calculated_config_sha256 = hashlib.sha256(
        canonical_input.encode("utf-8")
    ).hexdigest()
    if calculated_config_sha256 != source_config_sha256:
        raise ArtifactValidationError(
            "QALC Core configuration fingerprint does not match its preserved input"
        )
    timestamp = _text(
        provenance.get("executed_at_utc"),
        "QALC Core engine result provenance.executed_at_utc",
    )
    source_result_sha256 = hashlib.sha256(
        _canonical_json(envelope).encode("utf-8")
    ).hexdigest()
    return (
        envelope, engine, report, engine_version, source_config_sha256,
        source_result_sha256, timestamp,
    )


def extract_qalc_core_wavefunction_state(
    engine_run_result: Mapping[str, Any],
    *,
    artifact_id: str | None = None,
) -> dict[str, Any]:
    """Extract the final QALC Core periodic-chain wavefunction without modification.

    V1 deliberately supports only the periodic-chain site basis, whose ordering
    is explicitly defined. Other geometries remain unsupported until their
    canonical basis-to-geometry maps are part of the native report contract.
    """
    (
        envelope, _engine, report, engine_version, source_config_sha256,
        source_result_sha256, timestamp,
    ) = _qalc_core_source_context(engine_run_result)
    input_configuration = _object(
        envelope["provenance"]["input_configuration"],
        "engine_run_result.provenance.input_configuration",
    )
    if input_configuration.get("model") != "periodic_chain" or report.get("model") != "periodic_chain":
        raise ArtifactValidationError(
            "wavefunction extraction v1 supports only the periodic_chain model"
        )
    metadata = _object(report.get("model_metadata"), "native QALC Core report.model_metadata")
    n_sites = input_configuration.get("n_sites")
    if isinstance(n_sites, bool) or not isinstance(n_sites, int) or n_sites < 4:
        raise ArtifactValidationError("periodic-chain input must preserve a valid n_sites value")
    if metadata.get("n_sites") != n_sites:
        raise ArtifactValidationError(
            "periodic-chain model metadata site count does not match its preserved input"
        )
    state = _object(report.get("final_state"), "native QALC Core report.final_state")
    amplitudes = _number_array(
        state.get("psi"), "native QALC Core final_state.psi", allow_complex=True
    )
    if len(amplitudes) != n_sites:
        raise ArtifactValidationError(
            "QALC Core final-state vector length does not match periodic-chain site count"
        )
    dt = _number(input_configuration.get("dt"), "QALC Core input dt")
    steps = input_configuration.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or dt <= 0:
        raise ArtifactValidationError(
            "QALC Core input must preserve a positive step count and time step"
        )
    expected_time = dt * steps
    actual_time = _number(state.get("time"), "native QALC Core final_state.time")
    if not math.isclose(actual_time, expected_time, rel_tol=1e-12, abs_tol=1e-14):
        raise ArtifactValidationError(
            "native final-state time does not match the requested periodic-chain propagation"
        )
    lattice_spacing = _number(
        input_configuration.get("lattice_spacing"),
        "QALC Core periodic-chain lattice_spacing",
    )
    if lattice_spacing <= 0:
        raise ArtifactValidationError("periodic-chain lattice_spacing must be positive")
    tolerance = _number(
        input_configuration.get("norm_tolerance"),
        "QALC Core input norm_tolerance",
    )
    if tolerance < 0:
        raise ArtifactValidationError("QALC Core norm_tolerance must be non-negative")
    if artifact_id is None:
        artifact_id = f"qalc-core-{source_result_sha256[:20]}-wavefunction"

    return create_artifact(
        artifact_id=artifact_id,
        artifact_type="qalc.wavefunction-state",
        producer={"engine_id": "qalc-core", "engine_version": engine_version},
        scientific_context={
            "units": {
                "energy": "eV",
                "time": "eV^-1 (hbar=1)",
                "amplitude": "dimensionless",
                "position": "lattice units",
            },
            "basis": {
                "model": "periodic_chain",
                "dimension": n_sites,
                "ordering": "one orbital per site; ascending periodic-chain site index 0..N-1",
                "site_positions": [float(index) * lattice_spacing for index in range(n_sites)],
                "lattice_spacing": lattice_spacing,
            },
            "normalization": {
                "convention": "sum_i |psi_i|^2",
                "consistency_tolerance": max(tolerance, 1e-12),
            },
            "boundary_conditions": {"spatial": "periodic ring"},
            "conventions": {"hbar": 1},
            "validation": {
                "source_state_completed": True,
                "note": "The vector is copied from the native final_state; no renormalization or phase fixing is performed.",
            },
        },
        payload={
            "time": actual_time,
            "amplitudes": state["psi"],
            "norm": _number(state.get("norm"), "native QALC Core final_state.norm"),
            "energy_expectation": _number(
                state.get("energy"), "native QALC Core final_state.energy"
            ),
            "energy_variance": _number(
                state.get("energy_variance"),
                "native QALC Core final_state.energy_variance",
            ),
            "is_stable": state.get("is_stable"),
        },
        provenance={
            "source_config_sha256": source_config_sha256,
            "source_result_sha256": source_result_sha256,
            "notes": (
                "Copied from the native completed QALC Core periodic-chain final state. "
                "The native engine result remains the authoritative full execution report."
            ),
        },
        created_at_utc=timestamp,
    )


def extract_qalc_core_hamiltonian_matrix(
    engine_run_result: Mapping[str, Any],
    *,
    artifact_id: str | None = None,
) -> dict[str, Any]:
    """Reconstruct a periodic-chain Hamiltonian from the hash-verified run input.

    The matrix is rebuilt with QALC Core's existing model constructor from the
    exact normalized input preserved in the engine result. It is not claimed to
    have been serialized by the native simulation report.
    """
    (
        envelope, _engine, report, engine_version, source_config_sha256,
        source_result_sha256, timestamp,
    ) = _qalc_core_source_context(engine_run_result)
    input_configuration = _object(
        envelope["provenance"]["input_configuration"],
        "engine_run_result.provenance.input_configuration",
    )
    if input_configuration.get("model") != "periodic_chain" or report.get("model") != "periodic_chain":
        raise ArtifactValidationError(
            "Hamiltonian extraction v1 supports only the periodic_chain model"
        )
    metadata = _object(report.get("model_metadata"), "native QALC Core report.model_metadata")
    n_sites = input_configuration.get("n_sites")
    if isinstance(n_sites, bool) or not isinstance(n_sites, int) or n_sites < 4:
        raise ArtifactValidationError("periodic-chain input must preserve a valid n_sites value")
    if metadata.get("n_sites") != n_sites:
        raise ArtifactValidationError(
            "periodic-chain model metadata site count does not match its preserved input"
        )
    try:
        from main_api import SimulationRequest, _make_model
        request = SimulationRequest.model_validate(input_configuration)
        hamiltonian, _initial_state, _model_metadata, _topology = _make_model(request)
        matrix = hamiltonian.toarray() if hasattr(hamiltonian, "toarray") else hamiltonian
    except Exception as exc:
        raise ArtifactValidationError(
            f"QALC Core could not reconstruct the periodic-chain Hamiltonian: {exc}"
        ) from exc
    import numpy as np

    matrix = np.asarray(matrix, dtype=np.complex128)
    if matrix.shape != (n_sites, n_sites) or not bool(np.all(np.isfinite(matrix))):
        raise ArtifactValidationError(
            "reconstructed periodic-chain Hamiltonian has invalid shape or non-finite values"
        )
    hermitian_error = float(np.linalg.norm(matrix - matrix.conj().T, ord="fro"))
    hermitian_tolerance = 1e-12
    if not math.isfinite(hermitian_error) or hermitian_error > hermitian_tolerance:
        raise ArtifactValidationError(
            f"reconstructed periodic-chain Hamiltonian is not Hermitian: residual={hermitian_error:.6g}"
        )
    lattice_spacing = _number(
        input_configuration.get("lattice_spacing"),
        "QALC Core periodic-chain lattice_spacing",
    )
    if lattice_spacing <= 0:
        raise ArtifactValidationError("periodic-chain lattice_spacing must be positive")
    hopping = _number(input_configuration.get("hopping_eV"), "QALC Core hopping_eV")
    onsite = _number(input_configuration.get("onsite_eV"), "QALC Core onsite_eV")
    for field, expected in (
        ("hopping_eV", hopping),
        ("onsite_eV", onsite),
        ("lattice_spacing", lattice_spacing),
    ):
        recorded = _number(
            metadata.get(field),
            f"native QALC Core model_metadata.{field}",
        )
        if not math.isclose(recorded, expected, rel_tol=1e-13, abs_tol=1e-14):
            raise ArtifactValidationError(
                f"native QALC Core model_metadata.{field} does not match the preserved input"
            )

    native_state = _object(
        report.get("final_state"),
        "native QALC Core report.final_state",
    )
    state_amplitudes = _number_array(
        native_state.get("psi"),
        "native QALC Core final_state.psi",
        allow_complex=True,
    )
    if len(state_amplitudes) != n_sites:
        raise ArtifactValidationError(
            "native final-state dimension does not match the reconstructed Hamiltonian"
        )
    vector = np.asarray(state_amplitudes, dtype=np.complex128)
    state_norm = float(np.real(np.vdot(vector, vector)))
    reported_norm = _number(native_state.get("norm"), "native QALC Core final_state.norm")
    energy_vector = matrix @ vector
    reconstructed_energy = float(np.real(np.vdot(vector, energy_vector)))
    centered_energy_vector = energy_vector - reconstructed_energy * vector
    reconstructed_variance = float(
        np.real(np.vdot(centered_energy_vector, centered_energy_vector))
    )
    for label, actual, reconstructed in (
        ("norm", reported_norm, state_norm),
        (
            "energy",
            _number(native_state.get("energy"), "native QALC Core final_state.energy"),
            reconstructed_energy,
        ),
        (
            "energy_variance",
            _number(
                native_state.get("energy_variance"),
                "native QALC Core final_state.energy_variance",
            ),
            reconstructed_variance,
        ),
    ):
        if not math.isclose(actual, reconstructed, rel_tol=1e-10, abs_tol=1e-12):
            raise ArtifactValidationError(
                f"native QALC Core final-state {label} does not match the reconstructed Hamiltonian"
            )
    if artifact_id is None:
        artifact_id = f"qalc-core-{source_result_sha256[:20]}-hamiltonian"

    return create_artifact(
        artifact_id=artifact_id,
        artifact_type="qalc.hamiltonian.matrix",
        producer={"engine_id": "qalc-core", "engine_version": engine_version},
        scientific_context={
            "units": {"energy": "eV"},
            "basis": {
                "model": "periodic_chain",
                "dimension": n_sites,
                "ordering": "one orbital per site; ascending periodic-chain site index 0..N-1",
                "site_positions": [float(index) * lattice_spacing for index in range(n_sites)],
                "lattice_spacing": lattice_spacing,
            },
            "boundary_conditions": {"spatial": "periodic ring"},
            "normalization": {"convention": "orthonormal_site_basis"},
            "conventions": {
                "hbar": 1,
                "hopping_eV": hopping,
                "onsite_eV": onsite,
                "construction": "QALC Core periodic_chain_system model builder",
            },
            "validation": {
                "hermiticity_frobenius_residual": hermitian_error,
                "hermiticity_tolerance": hermitian_tolerance,
                "reconstruction": "rebuilt from the exact normalized, SHA-256-verified engine input",
            },
        },
        payload={
            "representation": "dense-row-major",
            "matrix_kind": "hamiltonian",
            "shape": [n_sites, n_sites],
            "hermitian": True,
            "hermitian_tolerance": hermitian_tolerance,
            "values": [
                [
                    {"real": float(value.real), "imag": float(value.imag)}
                    for value in row
                ]
                for row in matrix
            ],
        },
        provenance={
            "source_config_sha256": source_config_sha256,
            "source_result_sha256": source_result_sha256,
            "notes": (
                "Reconstructed by the QALC Core periodic-chain model builder from the "
                "hash-verified normalized input; the source run's native report is unchanged."
            ),
        },
        created_at_utc=timestamp,
    )


def diagonalize_hermitian_hamiltonian_artifact(
    hamiltonian_artifact: Mapping[str, Any],
    *,
    tolerance: float = 1e-10,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Diagonalize a validated Hermitian Hamiltonian artifact into spectrum/eigenpairs.

    V1 supports an ordinary orthonormal-basis Hamiltonian only. Generalized
    eigenproblems requiring an overlap matrix are rejected rather than silently
    treated as ordinary eigenproblems.
    """
    import numpy as np

    parent = validate_artifact(hamiltonian_artifact)
    if parent["artifact_type"] != "qalc.hamiltonian.matrix":
        raise ArtifactValidationError("diagonalization requires a qalc.hamiltonian.matrix artifact")
    matrix_payload = parent["payload"]
    if matrix_payload.get("matrix_kind") != "hamiltonian" or matrix_payload.get("hermitian") is not True:
        raise ArtifactValidationError(
            "diagonalization requires an explicitly Hermitian Hamiltonian matrix"
        )
    context = parent["scientific_context"]
    basis = _object(context.get("basis"), "Hamiltonian scientific_context.basis")
    _text(basis.get("ordering"), "Hamiltonian basis ordering")
    convention = _text(
        _object(context.get("normalization"), "Hamiltonian scientific_context.normalization").get("convention"),
        "Hamiltonian basis normalization convention",
    )
    if convention not in {"orthonormal_basis", "orthonormal_site_basis"}:
        raise ArtifactValidationError(
            "ordinary Hermitian diagonalization requires an explicitly orthonormal basis"
        )
    threshold = _number(tolerance, "diagonalization tolerance")
    if threshold <= 0:
        raise ArtifactValidationError("diagonalization tolerance must be positive")
    rows = matrix_payload["values"]
    matrix = np.asarray([
        [_complex(value, f"H[{i},{j}]") for j, value in enumerate(row)]
        for i, row in enumerate(rows)
    ], dtype=np.complex128)
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    except np.linalg.LinAlgError as exc:
        raise ArtifactValidationError(f"Hermitian diagonalization failed: {exc}") from exc
    residual = float(
        np.linalg.norm(matrix @ eigenvectors - eigenvectors * eigenvalues[np.newaxis, :], ord="fro")
        / max(float(np.linalg.norm(matrix, ord="fro")), 1.0)
    )
    orthogonality = float(
        np.linalg.norm(eigenvectors.conj().T @ eigenvectors - np.eye(matrix.shape[0]), ord="fro")
    )
    if not math.isfinite(residual) or not math.isfinite(orthogonality):
        raise ArtifactValidationError("diagonalization produced non-finite validation residuals")
    if residual > threshold or orthogonality > threshold:
        raise ArtifactValidationError(
            "diagonalization residual exceeds requested tolerance "
            f"(eigenpair={residual:.6g}, orthogonality={orthogonality:.6g}, tolerance={threshold:.6g})"
        )

    parent_hash = artifact_sha256(parent)
    source_provenance = parent["provenance"]
    provenance: dict[str, Any] = {
        "parent_artifact_ids": [parent["artifact_id"]],
        "notes": f"Derived from parent artifact SHA-256 {parent_hash}.",
    }
    for key in ("source_config_sha256", "source_result_sha256"):
        if key in source_provenance:
            provenance[key] = source_provenance[key]
    producer = dict(parent["producer"])
    inherited_context: dict[str, Any] = {
        "units": dict(context["units"]),
        "basis": dict(basis),
        "normalization": {"convention": "euclidean_l2", "consistency_tolerance": threshold},
        "boundary_conditions": dict(context.get("boundary_conditions", {})),
        "conventions": {
            **dict(context.get("conventions", {})),
            "eigensolver": "numpy.linalg.eigh",
            "eigenvector_layout": "one normalized state-major vector per eigenvalue",
            "phase_convention": "raw NumPy LAPACK eigenvector gauge; phases and degenerate-subspace bases are not canonicalized",
        },
        "validation": {
            "eigenpair_relative_frobenius_residual": residual,
            "orthogonality_frobenius_residual": orthogonality,
            "requested_tolerance": threshold,
            "status": "passed",
        },
    }
    eigensystem_id = f"qalc-eig-{parent_hash[:20]}-eigenpairs"
    spectrum_id = f"qalc-eig-{parent_hash[:20]}-spectrum"
    eigen_artifact = create_artifact(
        artifact_id=eigensystem_id,
        artifact_type="qalc.eigensystem",
        producer=producer,
        scientific_context=inherited_context,
        payload={
            "eigenvalues": [float(value) for value in eigenvalues],
            "eigenvectors": [
                [
                    {"real": float(value.real), "imag": float(value.imag)}
                    for value in eigenvectors[:, index]
                ]
                for index in range(eigenvectors.shape[1])
            ],
        },
        provenance=provenance,
        created_at_utc=parent["created_at_utc"],
    )
    spectrum_context = {
        "units": dict(context["units"]),
        "basis": dict(basis),
        "conventions": {"eigensolver": "numpy.linalg.eigh"},
        "validation": {
            "eigenpair_relative_frobenius_residual": residual,
            "orthogonality_frobenius_residual": orthogonality,
            "requested_tolerance": threshold,
            "status": "passed",
        },
    }
    spectrum_artifact = create_artifact(
        artifact_id=spectrum_id,
        artifact_type="qalc.spectrum",
        producer=producer,
        scientific_context=spectrum_context,
        payload={"energy_values": [float(value) for value in eigenvalues]},
        provenance=provenance,
        created_at_utc=parent["created_at_utc"],
    )
    return spectrum_artifact, eigen_artifact


__all__ = [
    "ARTIFACT_SCHEMA",
    "ARTIFACT_SCHEMA_VERSION",
    "ARTIFACT_TYPES",
    "ArtifactValidationError",
    "create_artifact",
    "validate_artifact",
    "artifact_sha256",
    "extract_superatom_radial_eigensystem",
    "extract_qalc_core_validation_report",
    "extract_qalc_core_wavefunction_state",
    "extract_qalc_core_hamiltonian_matrix",
    "diagonalize_hermitian_hamiltonian_artifact",
]
