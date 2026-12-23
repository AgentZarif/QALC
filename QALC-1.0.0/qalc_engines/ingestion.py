"""Auditable ingestion of supported engine outputs into a local artifact store."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any

from .artifact_store import ArtifactStore
from .artifacts import (
    diagonalize_hermitian_hamiltonian_artifact,
    extract_qalc_core_hamiltonian_matrix,
    extract_qalc_core_validation_report,
    extract_qalc_core_wavefunction_state,
    extract_superatom_radial_eigensystem,
    extract_furqan_pde_run_diagnostics,
)

INGESTION_SCHEMA = "qalc.experiment-artifact-ingestion"
INGESTION_SCHEMA_VERSION = 1
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ArtifactIngestionError(ValueError):
    """Raised when an experiment result cannot be safely ingested."""


def _canonical_json(value: Any) -> str:
    def check(item: Any, label: str = "value") -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise ArtifactIngestionError(
                        f"{label} contains a non-string JSON object key"
                    )
                check(child, f"{label}.{key}")
        elif isinstance(item, list):
            for index, child in enumerate(item):
                check(child, f"{label}[{index}]")
        elif item is None or isinstance(item, (str, bool, int)):
            return
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise ArtifactIngestionError(f"{label} contains a non-finite number")
        else:
            raise ArtifactIngestionError(
                f"{label} contains a non-JSON value ({type(item).__name__})"
            )

    check(value)
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ArtifactIngestionError(f"value is not strict JSON: {exc}") from exc


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ArtifactIngestionError(f"{label} must be a JSON object")
    return dict(value)


def _hash(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ArtifactIngestionError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _task_error(stage: str, exc: Exception) -> dict[str, str]:
    return {
        "stage": stage,
        "error_type": type(exc).__name__,
        "message": str(exc)[:2000],
    }


def _store_one(
    store: ArtifactStore,
    artifact: dict[str, Any],
    *,
    task_id: str,
    engine_id: str,
    calculation_id: str | None = None,
) -> dict[str, Any]:
    stored = store.put(artifact)
    entry = {
        "task_id": task_id,
        "engine_id": engine_id,
        "artifact_id": artifact["artifact_id"],
        "artifact_type": artifact["artifact_type"],
        "sha256": stored["sha256"],
        "created": stored["created"],
        "deduplicated": stored["deduplicated"],
    }
    if calculation_id is not None:
        entry["calculation_id"] = calculation_id
    return entry


def ingest_experiment_artifacts(
    experiment_result: Mapping[str, Any],
    store: ArtifactStore | str | Path,
) -> dict[str, Any]:
    """Extract currently supported typed artifacts from an experiment result.

    The source experiment result is treated as read-only. Each successful task
    is checked against its recorded result hash before any extraction begins.
    Unsupported engine operations are recorded as skips, not reinterpreted.
    """
    started = _utc_now()
    clock = time.perf_counter()
    result = _object(experiment_result, "experiment_result")
    _canonical_json(result)

    if result.get("schema") != "qalc.experiment-run-result" or result.get("schema_version") != 1:
        raise ArtifactIngestionError(
            "experiment_result must use qalc.experiment-run-result schema version 1"
        )
    if result.get("status") not in {"succeeded", "partial_failure", "failed"}:
        raise ArtifactIngestionError("experiment_result.status is not supported")
    experiment_metadata = _object(
        result.get("experiment"), "experiment_result.experiment"
    )
    provenance = _object(result.get("provenance"), "experiment_result.provenance")
    input_manifest = _object(
        provenance.get("input_manifest"),
        "experiment_result.provenance.input_manifest",
    )
    input_sha256 = _hash(
        provenance.get("input_sha256"),
        "experiment_result.provenance.input_sha256",
    )
    input_experiment = _object(
        input_manifest.get("experiment"),
        "experiment_result.provenance.input_manifest.experiment",
    )
    if input_experiment != experiment_metadata:
        raise ArtifactIngestionError(
            "experiment metadata does not match the preserved input manifest"
        )
    calculated_input_hash = hashlib.sha256(
        _canonical_json(input_manifest).encode("utf-8")
    ).hexdigest()
    if calculated_input_hash != input_sha256:
        raise ArtifactIngestionError(
            "experiment manifest fingerprint does not match its preserved input"
        )

    tasks = result.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ArtifactIngestionError("experiment_result.tasks must be a non-empty array")
    task_order = provenance.get("task_order")
    if not isinstance(task_order, list):
        raise ArtifactIngestionError("experiment provenance.task_order must be an array")

    normalized_tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, task_value in enumerate(tasks):
        task = _object(task_value, f"experiment_result.tasks[{index}]")
        task_id = task.get("task_id")
        engine_id = task.get("engine_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ArtifactIngestionError(
                f"experiment_result.tasks[{index}].task_id must be a non-empty string"
            )
        if task_id in seen_ids:
            raise ArtifactIngestionError(f"duplicate experiment task ID {task_id!r}")
        seen_ids.add(task_id)
        if not isinstance(engine_id, str) or not engine_id.strip():
            raise ArtifactIngestionError(
                f"experiment_result.tasks[{index}].engine_id must be a non-empty string"
            )
        if task.get("status") not in {"succeeded", "failed"}:
            raise ArtifactIngestionError(
                f"experiment task {task_id!r} has an unsupported execution status"
            )
        _hash(task.get("config_sha256"), f"task {task_id!r}.config_sha256")
        normalized_tasks.append(task)
    if task_order != [task["task_id"] for task in normalized_tasks]:
        raise ArtifactIngestionError(
            "experiment provenance.task_order does not match the returned task order"
        )

    execution = _object(result.get("execution"), "experiment_result.execution")
    succeeded_tasks = sum(task["status"] == "succeeded" for task in normalized_tasks)
    failed_tasks = len(normalized_tasks) - succeeded_tasks
    for field, expected in (
        ("task_count", len(normalized_tasks)),
        ("succeeded_tasks", succeeded_tasks),
        ("failed_tasks", failed_tasks),
    ):
        if execution.get(field) != expected:
            raise ArtifactIngestionError(
                f"experiment execution.{field} does not match the returned task outcomes"
            )
    expected_status = (
        "succeeded" if failed_tasks == 0
        else ("partial_failure" if succeeded_tasks else "failed")
    )
    if result["status"] != expected_status:
        raise ArtifactIngestionError(
            "experiment overall status does not match the returned task outcomes"
        )

    target_store = store if isinstance(store, ArtifactStore) else ArtifactStore(store)
    task_reports: list[dict[str, Any]] = []
    artifact_entries: list[dict[str, Any]] = []
    error_count = 0
    skipped_count = 0

    for task in normalized_tasks:
        task_id = task["task_id"]
        engine_id = task["engine_id"]
        task_report: dict[str, Any] = {
            "task_id": task_id,
            "engine_id": engine_id,
            "source_status": task["status"],
            "status": None,
            "artifacts": [],
            "skipped": [],
            "errors": [],
        }
        if task["status"] == "failed":
            task_report["status"] = "source_task_failed"
            task_report["skipped"].append({
                "reason": "source_task_failed",
                "message": task.get("error", {}).get("message", "source task failed")
                if isinstance(task.get("error"), Mapping) else "source task failed",
            })
            skipped_count += 1
            task_reports.append(task_report)
            continue

        try:
            envelope = _object(task.get("result"), f"task {task_id!r}.result")
            result_digest = _hash(
                task.get("result_sha256"),
                f"task {task_id!r}.result_sha256",
            )
            actual_digest = hashlib.sha256(
                _canonical_json(envelope).encode("utf-8")
            ).hexdigest()
            if actual_digest != result_digest:
                raise ArtifactIngestionError(
                    "task result fingerprint does not match its preserved engine result"
                )
            if envelope.get("schema") != "qalc.engine-run-result" or envelope.get("schema_version") != 1:
                raise ArtifactIngestionError(
                    "task result must use qalc.engine-run-result schema version 1"
                )
            engine = _object(envelope.get("engine"), f"task {task_id!r}.result.engine")
            if engine.get("id") != engine_id:
                raise ArtifactIngestionError(
                    "task engine ID does not match the engine result envelope"
                )
        except Exception as exc:
            task_report["status"] = "failed"
            task_report["errors"].append(_task_error("source_integrity", exc))
            error_count += 1
            task_reports.append(task_report)
            continue

        if engine_id == "qalc-core":
            try:
                artifact = extract_qalc_core_validation_report(envelope)
                entry = _store_one(
                    target_store, artifact, task_id=task_id, engine_id=engine_id
                )
                task_report["artifacts"].append(entry)
                artifact_entries.append(entry)
            except Exception as exc:
                task_report["errors"].append(_task_error("qalc_core_validation_extraction_or_storage", exc))
                error_count += 1

            envelope_provenance = envelope.get("provenance")
            input_configuration = (
                envelope_provenance.get("input_configuration", {})
                if isinstance(envelope_provenance, Mapping) else {}
            )
            model_id = input_configuration.get("model") if isinstance(input_configuration, Mapping) else None
            native_value = envelope.get("native_result")
            native_report = (
                native_value.get("report", {})
                if isinstance(native_value, Mapping) else {}
            )
            reported_model = native_report.get("model") if isinstance(native_report, Mapping) else None
            if model_id != "periodic_chain" or reported_model != "periodic_chain":
                skipped_count += 1
                task_report["skipped"].append({
                    "reason": "unsupported_qalc_core_model_artifacts",
                    "model": model_id,
                    "supported_model": "periodic_chain",
                    "message": (
                        "The run's model or native report does not expose the currently "
                        "supported periodic-chain basis contract. Its scoped validation "
                        "report was still ingested."
                    ),
                })
            else:
                try:
                    wavefunction = extract_qalc_core_wavefunction_state(envelope)
                    entry = _store_one(
                        target_store, wavefunction, task_id=task_id, engine_id=engine_id
                    )
                    task_report["artifacts"].append(entry)
                    artifact_entries.append(entry)
                except Exception as exc:
                    task_report["errors"].append(
                        _task_error("qalc_core_wavefunction_extraction_or_storage", exc)
                    )
                    error_count += 1

                try:
                    hamiltonian = extract_qalc_core_hamiltonian_matrix(envelope)
                    entry = _store_one(
                        target_store, hamiltonian, task_id=task_id, engine_id=engine_id
                    )
                    task_report["artifacts"].append(entry)
                    artifact_entries.append(entry)
                    spectrum, eigensystem = diagonalize_hermitian_hamiltonian_artifact(
                        hamiltonian
                    )
                    for derived in (spectrum, eigensystem):
                        entry = _store_one(
                            target_store, derived, task_id=task_id, engine_id=engine_id
                        )
                        task_report["artifacts"].append(entry)
                        artifact_entries.append(entry)
                except Exception as exc:
                    task_report["errors"].append(
                        _task_error("qalc_core_hamiltonian_analysis_or_storage", exc)
                    )
                    error_count += 1
        elif engine_id == "furqan":
            try:
                artifact = extract_furqan_pde_run_diagnostics(envelope)
                entry = _store_one(
                    target_store, artifact, task_id=task_id, engine_id=engine_id
                )
                task_report["artifacts"].append(entry)
                artifact_entries.append(entry)
            except Exception as exc:
                task_report["errors"].append(
                    _task_error("furqan_diagnostics_extraction_or_storage", exc)
                )
                error_count += 1
        elif engine_id == "superatom-ti":
            try:
                native = _object(
                    envelope.get("native_result"),
                    f"task {task_id!r}.result.native_result",
                )
                report = _object(
                    native.get("report"),
                    f"task {task_id!r}.result.native_result.report",
                )
                calculations = report.get("calculations")
                if not isinstance(calculations, list):
                    raise ArtifactIngestionError(
                        "Superatom native report calculations must be an array"
                    )
                supported = [
                    calculation for calculation in calculations
                    if isinstance(calculation, Mapping)
                    and calculation.get("operation") == "fd_eigensystem"
                ]
                for calculation in calculations:
                    if (
                        not isinstance(calculation, Mapping)
                        or calculation.get("operation") != "fd_eigensystem"
                    ):
                        skipped_count += 1
                        task_report["skipped"].append({
                            "calculation_id": calculation.get("id")
                            if isinstance(calculation, Mapping) else None,
                            "reason": "unsupported_calculation_operation",
                            "operation": calculation.get("operation")
                            if isinstance(calculation, Mapping) else None,
                        })
                for calculation in supported:
                    calculation_id = calculation.get("id")
                    if not isinstance(calculation_id, str) or not calculation_id.strip():
                        raise ArtifactIngestionError(
                            "Superatom fd_eigensystem calculation must have an ID"
                        )
                    calculation_result = calculation.get("result")
                    if (
                        isinstance(calculation_result, Mapping)
                        and calculation_result.get("status") != "states_found"
                    ):
                        skipped_count += 1
                        task_report["skipped"].append({
                            "calculation_id": calculation_id,
                            "reason": "no_radial_states",
                            "native_status": calculation_result.get("status"),
                        })
                        continue
                    try:
                        artifact = extract_superatom_radial_eigensystem(
                            envelope, calculation_id
                        )
                        entry = _store_one(
                            target_store,
                            artifact,
                            task_id=task_id,
                            engine_id=engine_id,
                            calculation_id=calculation_id,
                        )
                        task_report["artifacts"].append(entry)
                        artifact_entries.append(entry)
                    except Exception as exc:
                        task_report["errors"].append(_task_error(
                            f"superatom_extraction:{calculation_id}", exc
                        ))
                        error_count += 1
            except Exception as exc:
                task_report["errors"].append(_task_error("superatom_report", exc))
                error_count += 1
        else:
            task_report["skipped"].append({
                "reason": "unsupported_engine",
                "message": f"No typed artifact extractor is registered for {engine_id!r}.",
            })
            skipped_count += 1

        if task_report["errors"]:
            task_report["status"] = "partial" if task_report["artifacts"] else "failed"
        elif task_report["artifacts"] and task_report["skipped"]:
            task_report["status"] = "partial"
        elif task_report["artifacts"]:
            task_report["status"] = "ingested"
        else:
            task_report["status"] = "no_supported_artifacts"
        task_reports.append(task_report)

    artifact_count = len(artifact_entries)
    if artifact_count == 0:
        source_failures = any(
            task_report["status"] == "source_task_failed"
            for task_report in task_reports
        )
        overall_status = "failed" if error_count or source_failures else "no_artifacts"
    elif error_count or skipped_count:
        overall_status = "partial"
    else:
        overall_status = "ingested"

    return {
        "schema": INGESTION_SCHEMA,
        "schema_version": INGESTION_SCHEMA_VERSION,
        "experiment": result.get("experiment", {}),
        "status": overall_status,
        "source_experiment_sha256": hashlib.sha256(
            _canonical_json(result).encode("utf-8")
        ).hexdigest(),
        "source_input_sha256": input_sha256,
        "started_at_utc": started,
        "finished_at_utc": _utc_now(),
        "duration_seconds": round(time.perf_counter() - clock, 6),
        "summary": {
            "task_count": len(task_reports),
            "artifact_count": artifact_count,
            "skipped_count": skipped_count,
            "error_count": error_count,
            "store_object_count": len(target_store.list()),
        },
        "store": {
            "schema": "qalc.artifact-store",
            "schema_version": 1,
        },
        "tasks": task_reports,
        "artifacts": artifact_entries,
        "scientific_scope": {
            "native_extraction_and_explicit_analysis_only": True,
            "physical_coupling_implied": False,
            "note": (
                "Only explicitly supported native result types and the documented "
                "periodic-chain Hamiltonian reconstruction/ordinary Hermitian "
                "diagonalization are performed. Skipped operations remain in the "
                "source experiment result; no unit conversion, basis inference, "
                "overlap-matrix reduction or cross-engine conversion is performed."
            ),
        },
    }


__all__ = [
    "ArtifactIngestionError",
    "INGESTION_SCHEMA",
    "INGESTION_SCHEMA_VERSION",
    "ingest_experiment_artifacts",
]
