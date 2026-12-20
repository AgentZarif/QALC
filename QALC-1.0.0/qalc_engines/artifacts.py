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
    "superatom.radial-eigensystem",
    "qalc.validation-report",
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
    number = float(value)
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
    _text(
        _object(context.get("normalization"), "scientific_context.normalization").get("convention"),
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
    if payload.get("status") not in {"passed", "failed", "indeterminate"}:
        raise ArtifactValidationError(
            "validation report status must be passed, failed, or indeterminate"
        )
    checks = payload.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ArtifactValidationError("validation report checks must be a non-empty array")
    for index, value in enumerate(checks):
        check = _object(value, f"payload.checks[{index}]")
        _text(check.get("name"), f"payload.checks[{index}].name")
        if check.get("status") not in {"passed", "failed", "indeterminate", "not_run"}:
            raise ArtifactValidationError(
                f"payload.checks[{index}].status is not a supported validation status"
            )


def validate_artifact(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return a strict-JSON copy of one versioned artifact."""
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
    elif artifact_type == "superatom.radial-eigensystem":
        _validate_radial_eigensystem(context, data)
    elif artifact_type == "qalc.validation-report":
        _validate_validation_report(data)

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


__all__ = [
    "ARTIFACT_SCHEMA",
    "ARTIFACT_SCHEMA_VERSION",
    "ARTIFACT_TYPES",
    "ArtifactValidationError",
    "create_artifact",
    "validate_artifact",
    "artifact_sha256",
]
