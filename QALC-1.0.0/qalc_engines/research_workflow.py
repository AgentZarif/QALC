"""Dependency-aware, typed-artifact research workflows for QALC.

This workflow contract is separate from qalc.experiment v1. It adds an
explicit task DAG and typed artifact references without changing the semantics
of the already-published independent-task experiment schema.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
import re
import time
from typing import Any

from .artifacts import (
    ArtifactValidationError,
    artifact_sha256,
    diagonalize_hermitian_hamiltonian_artifact,
    extract_qalc_core_hamiltonian_matrix,
    extract_qalc_core_validation_report,
    extract_qalc_core_wavefunction_state,
    extract_superatom_radial_eigensystem,
    extract_furqan_pde_run_diagnostics,
)
from .registry import EngineError, canonical_engine_id
from .runner import run_engine_in_workflow
from .result_status import native_execution_halt_message

WORKFLOW_SCHEMA = "qalc.workflow"
WORKFLOW_SCHEMA_VERSION = 1
WORKFLOW_RESULT_SCHEMA = "qalc.workflow-run-result"
WORKFLOW_RESULT_SCHEMA_VERSION = 1
MAX_WORKFLOW_TASKS = 16
MAX_WORKFLOW_WORKERS = 4


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _assert_strict_json_shape(value: Any, label: str = "workflow") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise EngineError(f"{label} object keys must be strings")
            _assert_strict_json_shape(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_strict_json_shape(item, f"{label}[{index}]")
    elif value is None or isinstance(value, (str, bool, int)):
        return
    elif isinstance(value, float) and math.isfinite(value):
        return
    else:
        raise EngineError(f"{label} contains a non-JSON value or non-finite number")


def _canonical_json(value: Any) -> str:
    _assert_strict_json_shape(value)
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise EngineError(f"workflow must contain strict JSON-compatible values: {exc}") from exc


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise EngineError(f"{label} must be a JSON object")
    if any(not isinstance(key, str) for key in value):
        raise EngineError(f"{label} object keys must be strings")
    return dict(value)


def _identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", value
    ):
        raise EngineError(f"{label} must be a valid 1–64 character identifier")
    return value


def _validate_workflow(request: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int]:
    payload = _object(request, "workflow request")
    unknown = sorted(set(payload) - {"schema", "schema_version", "workflow", "execution", "tasks"})
    if unknown:
        raise EngineError(f"unsupported workflow fields: {', '.join(unknown)}")
    if payload.get("schema") != WORKFLOW_SCHEMA:
        raise EngineError(f"schema must be {WORKFLOW_SCHEMA!r}")
    if payload.get("schema_version") != WORKFLOW_SCHEMA_VERSION:
        raise EngineError(f"schema_version must be {WORKFLOW_SCHEMA_VERSION}")

    metadata = _object(payload.get("workflow", {}), "workflow metadata")
    metadata_unknown = sorted(set(metadata) - {"id", "title", "description", "tags"})
    if metadata_unknown:
        raise EngineError(f"unsupported workflow metadata fields: {', '.join(metadata_unknown)}")
    workflow_id = _identifier(metadata.get("id", "workflow"), "workflow.id")
    title = metadata.get("title", workflow_id)
    if not isinstance(title, str) or not title.strip():
        raise EngineError("workflow.title must be a non-empty string")
    description = metadata.get("description", "")
    if not isinstance(description, str):
        raise EngineError("workflow.description must be a string")
    tags = metadata.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise EngineError("workflow.tags must be an array of strings")

    execution = _object(payload.get("execution", {}), "execution")
    execution_unknown = sorted(set(execution) - {"max_workers"})
    if execution_unknown:
        raise EngineError(f"unsupported execution fields: {', '.join(execution_unknown)}")
    requested_workers = execution.get("max_workers", 2)
    if isinstance(requested_workers, bool) or not isinstance(requested_workers, int):
        raise EngineError("execution.max_workers must be an integer")
    if not 1 <= requested_workers <= MAX_WORKFLOW_WORKERS:
        raise EngineError(f"execution.max_workers must be between 1 and {MAX_WORKFLOW_WORKERS}")

    raw_tasks = payload.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise EngineError("tasks must be a non-empty array")
    if len(raw_tasks) > MAX_WORKFLOW_TASKS:
        raise EngineError(f"a workflow may contain at most {MAX_WORKFLOW_TASKS} tasks")

    tasks: dict[str, dict[str, Any]] = {}
    task_order: list[str] = []
    for index, raw in enumerate(raw_tasks):
        item = _object(raw, f"tasks[{index}]")
        task_id = _identifier(item.get("id"), f"tasks[{index}].id")
        if task_id in tasks:
            raise EngineError(f"duplicate workflow task id {task_id!r}")
        kind = item.get("kind")
        if not isinstance(kind, str) or kind not in {"engine", "analysis"}:
            raise EngineError(f"tasks[{index}].kind must be 'engine' or 'analysis'")
        dependencies = item.get("depends_on", [])
        if not isinstance(dependencies, list):
            raise EngineError(f"tasks[{index}].depends_on must be an array of task IDs")
        normalized_dependencies = [
            _identifier(value, f"tasks[{index}].depends_on item") for value in dependencies
        ]
        if len(set(normalized_dependencies)) != len(normalized_dependencies):
            raise EngineError(f"tasks[{index}].depends_on contains duplicate task IDs")
        if task_id in normalized_dependencies:
            raise EngineError(f"workflow task {task_id!r} cannot depend on itself")

        if kind == "engine":
            allowed = {"id", "kind", "engine", "config", "depends_on"}
            missing = {"engine", "config"} - set(item)
            if missing:
                raise EngineError(
                    f"engine task {task_id!r} is missing fields: {', '.join(sorted(missing))}"
                )
            if set(item) - allowed:
                raise EngineError(
                    f"engine task {task_id!r} contains unsupported fields: "
                    f"{', '.join(sorted(set(item) - allowed))}"
                )
            engine_id = canonical_engine_id(item["engine"])
            config = _object(item["config"], f"engine task {task_id!r}.config")
            normalized = {
                "id": task_id,
                "kind": "engine",
                "engine": engine_id,
                "config": json.loads(_canonical_json(config)),
                "depends_on": normalized_dependencies,
            }
        else:
            allowed = {
                "id", "kind", "operation", "input", "tolerance", "depends_on"
            }
            required = {"operation", "input", "depends_on"}
            missing = required - set(item)
            if missing:
                raise EngineError(
                    f"analysis task {task_id!r} is missing fields: {', '.join(sorted(missing))}"
                )
            if set(item) - allowed:
                raise EngineError(
                    f"analysis task {task_id!r} contains unsupported fields: "
                    f"{', '.join(sorted(set(item) - allowed))}"
                )
            if item["operation"] != "diagonalize_hermitian":
                raise EngineError(
                    f"analysis task {task_id!r} has unsupported operation {item['operation']!r}"
                )
            source = _object(item["input"], f"analysis task {task_id!r}.input")
            if set(source) != {"task_id", "artifact_type"}:
                raise EngineError(
                    f"analysis task {task_id!r}.input must contain task_id and artifact_type only"
                )
            source_task = _identifier(source.get("task_id"), f"analysis task {task_id!r}.input.task_id")
            if source.get("artifact_type") != "qalc.hamiltonian.matrix":
                raise EngineError(
                    "diagonalize_hermitian currently requires input artifact_type "
                    "'qalc.hamiltonian.matrix'"
                )
            if source_task not in normalized_dependencies:
                raise EngineError(
                    f"analysis task {task_id!r} must depend on its Hamiltonian source task {source_task!r}"
                )
            tolerance = item.get("tolerance", 1e-10)
            if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
                raise EngineError(f"analysis task {task_id!r}.tolerance must be a finite positive number")
            try:
                tolerance_value = float(tolerance)
            except (OverflowError, ValueError) as exc:
                raise EngineError(
                    f"analysis task {task_id!r}.tolerance must be finite and positive"
                ) from exc
            if not math.isfinite(tolerance_value) or tolerance_value <= 0.0:
                raise EngineError(f"analysis task {task_id!r}.tolerance must be finite and positive")
            normalized = {
                "id": task_id,
                "kind": "analysis",
                "operation": "diagonalize_hermitian",
                "input": {"task_id": source_task, "artifact_type": "qalc.hamiltonian.matrix"},
                "tolerance": tolerance_value,
                "depends_on": normalized_dependencies,
            }

        tasks[task_id] = normalized
        task_order.append(task_id)

    for task_id, task in tasks.items():
        for dependency in task["depends_on"]:
            if dependency not in tasks:
                raise EngineError(
                    f"workflow task {task_id!r} depends on unknown task {dependency!r}"
                )
            if tasks[dependency]["kind"] == "analysis":
                raise EngineError(
                    "workflow v1 only permits engine tasks as artifact producers; "
                    f"{dependency!r} is an analysis task"
                )

    # A deterministic Kahn pass rejects dependency cycles before any engine is run.
    indegree = {task_id: len(task["depends_on"]) for task_id, task in tasks.items()}
    children: dict[str, list[str]] = {task_id: [] for task_id in tasks}
    for task_id, task in tasks.items():
        for dependency in task["depends_on"]:
            children[dependency].append(task_id)
    ready = [task_id for task_id in task_order if indegree[task_id] == 0]
    visited = 0
    while ready:
        current = ready.pop(0)
        visited += 1
        for child in children[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if visited != len(tasks):
        raise EngineError("workflow task dependency graph contains a cycle")

    normalized_manifest = {
        "schema": WORKFLOW_SCHEMA,
        "schema_version": WORKFLOW_SCHEMA_VERSION,
        "workflow": {
            "id": workflow_id,
            "title": title,
            "description": description,
            "tags": tags,
        },
        "execution": {"max_workers": requested_workers},
        "tasks": [tasks[task_id] for task_id in task_order],
    }
    return normalized_manifest, tasks, requested_workers


def _engine_artifacts(envelope: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Extract only explicitly supported typed artifacts from one engine run."""
    artifacts: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    engine = envelope["engine"]["id"]
    if engine == "qalc-core":
        extractors = [extract_qalc_core_validation_report]
        input_config = envelope.get("provenance", {}).get("input_configuration", {})
        native_report = envelope.get("native_result", {}).get("report", {})
        model = input_config.get("model") if isinstance(input_config, Mapping) else None
        report_model = native_report.get("model") if isinstance(native_report, Mapping) else None
        if model == report_model == "periodic_chain":
            extractors.extend([
                extract_qalc_core_wavefunction_state,
                extract_qalc_core_hamiltonian_matrix,
            ])
        else:
            skipped.append({
                "reason": "unsupported_qalc_core_model_artifacts",
                "model": model,
                "supported_model": "periodic_chain",
            })
        for extractor in extractors:
            try:
                artifacts.append(extractor(envelope))
            except Exception as exc:
                errors.append({"stage": extractor.__name__, "message": str(exc)[:2000]})
    elif engine == "furqan":
        try:
            artifacts.append(extract_furqan_pde_run_diagnostics(envelope))
        except Exception as exc:
            errors.append({
                "stage": "furqan_diagnostics_extraction",
                "message": str(exc)[:2000],
            })
    elif engine == "superatom-ti":
        native = _object(envelope.get("native_result"), "Superatom native result")
        report = _object(native.get("report"), "Superatom native report")
        calculations = report.get("calculations")
        if not isinstance(calculations, list):
            errors.append({"stage": "superatom_report", "message": "native calculations must be an array"})
        else:
            for calculation in calculations:
                if not isinstance(calculation, Mapping) or calculation.get("operation") != "fd_eigensystem":
                    skipped.append({
                        "reason": "unsupported_calculation_operation",
                        "calculation_id": calculation.get("id") if isinstance(calculation, Mapping) else None,
                    })
                    continue
                calculation_id = calculation.get("id")
                result = calculation.get("result")
                if not isinstance(result, Mapping) or result.get("status") != "states_found":
                    skipped.append({
                        "reason": "no_radial_states",
                        "calculation_id": calculation_id if isinstance(calculation_id, str) else None,
                    })
                    continue
                try:
                    artifacts.append(extract_superatom_radial_eigensystem(envelope, calculation_id))
                except Exception as exc:
                    errors.append({
                        "stage": f"superatom_extraction:{calculation_id}",
                        "message": str(exc)[:2000],
                    })
    return artifacts, skipped, errors


def run_research_workflow(request: Mapping[str, Any]) -> dict[str, Any]:
    """Execute a dependency-aware workflow using typed artifacts as explicit inputs.

    Independent ready nodes may execute concurrently. Downstream analysis tasks
    run only after their dependencies succeed and retrieve a typed artifact from
    the declared producer task. Dependency scheduling never implies physical
    coupling between the underlying models.
    """
    normalized, tasks, requested_workers = _validate_workflow(request)
    input_sha256 = hashlib.sha256(_canonical_json(normalized).encode("utf-8")).hexdigest()
    started_at = _utc_now()
    workflow_clock = time.perf_counter()
    max_workers = min(requested_workers, len(tasks))

    def execute_engine(task: dict[str, Any]) -> dict[str, Any]:
        started = _utc_now()
        clock = time.perf_counter()
        try:
            envelope = run_engine_in_workflow(task["engine"], task["config"])
            if not isinstance(envelope, Mapping):
                raise EngineError("engine returned a non-object result envelope")
            envelope_hash = hashlib.sha256(_canonical_json(envelope).encode("utf-8")).hexdigest()
            halt_message = native_execution_halt_message(envelope)
            if halt_message is not None:
                return {
                    "task_id": task["id"],
                    "kind": "engine",
                    "status": "failed",
                    "engine_id": task["engine"],
                    "depends_on": task["depends_on"],
                    "started_at_utc": started,
                    "finished_at_utc": _utc_now(),
                    "duration_seconds": round(time.perf_counter() - clock, 6),
                    "engine_result_sha256": envelope_hash,
                    "engine_result": dict(envelope),
                    "error": {
                        "type": "EngineExecutionHalted",
                        "message": halt_message,
                    },
                    "artifacts": [],
                    "skipped": [],
                    "artifact_errors": [],
                }
            artifacts, skipped, errors = _engine_artifacts(dict(envelope))
            artifact_records = [
                {
                    "artifact_id": artifact["artifact_id"],
                    "artifact_type": artifact["artifact_type"],
                    "artifact_sha256": artifact_sha256(artifact),
                    "artifact": artifact,
                }
                for artifact in artifacts
            ]
            return {
                "task_id": task["id"],
                "kind": "engine",
                "status": "succeeded",
                "engine_id": task["engine"],
                "depends_on": task["depends_on"],
                "started_at_utc": started,
                "finished_at_utc": _utc_now(),
                "duration_seconds": round(time.perf_counter() - clock, 6),
                "engine_result_sha256": envelope_hash,
                "engine_result": dict(envelope),
                "artifacts": artifact_records,
                "skipped": skipped,
                "artifact_errors": errors,
            }
        except Exception as exc:
            return {
                "task_id": task["id"],
                "kind": "engine",
                "status": "failed",
                "engine_id": task["engine"],
                "depends_on": task["depends_on"],
                "started_at_utc": started,
                "finished_at_utc": _utc_now(),
                "duration_seconds": round(time.perf_counter() - clock, 6),
                "error": {"type": type(exc).__name__, "message": str(exc)[:2000]},
                "artifacts": [],
                "skipped": [],
                "artifact_errors": [],
            }

    def execute_analysis(
        task: dict[str, Any],
        source_task_result: dict[str, Any],
    ) -> dict[str, Any]:
        started = _utc_now()
        clock = time.perf_counter()
        try:
            source = task["input"]
            match = next(
                (
                    entry for entry in source_task_result["artifacts"]
                    if entry["artifact_type"] == source["artifact_type"]
                ),
                None,
            )
            if match is None:
                raise ArtifactValidationError(
                    f"producer task {source['task_id']!r} did not publish "
                    f"the required {source['artifact_type']!r} artifact"
                )
            parent_artifact = match["artifact"]
            spectrum, eigensystem = diagonalize_hermitian_hamiltonian_artifact(
                parent_artifact,
                tolerance=task["tolerance"],
            )
            outputs = []
            for artifact in (spectrum, eigensystem):
                outputs.append({
                    "artifact_id": artifact["artifact_id"],
                    "artifact_type": artifact["artifact_type"],
                    "artifact_sha256": artifact_sha256(artifact),
                    "artifact": artifact,
                })
            return {
                "task_id": task["id"],
                "kind": "analysis",
                "status": "succeeded",
                "operation": task["operation"],
                "depends_on": task["depends_on"],
                "input": {
                    "task_id": source["task_id"],
                    "artifact_type": source["artifact_type"],
                    "artifact_id": match["artifact_id"],
                    "artifact_sha256": match["artifact_sha256"],
                },
                "started_at_utc": started,
                "finished_at_utc": _utc_now(),
                "duration_seconds": round(time.perf_counter() - clock, 6),
                "artifacts": outputs,
                "validation": eigensystem["scientific_context"]["validation"],
                "skipped": [],
                "artifact_errors": [],
            }
        except Exception as exc:
            return {
                "task_id": task["id"],
                "kind": "analysis",
                "status": "failed",
                "operation": task["operation"],
                "depends_on": task["depends_on"],
                "started_at_utc": started,
                "finished_at_utc": _utc_now(),
                "duration_seconds": round(time.perf_counter() - clock, 6),
                "error": {"type": type(exc).__name__, "message": str(exc)[:2000]},
                "artifacts": [],
                "skipped": [],
                "artifact_errors": [],
            }

    completed: dict[str, dict[str, Any]] = {}
    pending = set(tasks)
    while pending:
        ready = [
            task_id for task_id in tasks
            if task_id in pending
            and all(dependency in completed for dependency in tasks[task_id]["depends_on"])
        ]
        if not ready:
            raise EngineError("workflow scheduler found no ready task; dependency graph is cyclic")
        runnable: list[str] = []
        for task_id in ready:
            task = tasks[task_id]
            failed_dependencies = [
                dependency for dependency in task["depends_on"]
                if completed[dependency]["status"] != "succeeded"
            ]
            if failed_dependencies:
                completed[task_id] = {
                    "task_id": task_id,
                    "kind": task["kind"],
                    "status": "skipped",
                    "depends_on": task["depends_on"],
                    "started_at_utc": _utc_now(),
                    "finished_at_utc": _utc_now(),
                    "duration_seconds": 0.0,
                    "skipped": [{
                        "reason": "dependency_failed",
                        "dependencies": failed_dependencies,
                    }],
                    "artifacts": [],
                    "artifact_errors": [],
                }
                pending.remove(task_id)
            else:
                runnable.append(task_id)

        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qalc-dag") as pool:
            futures = {}
            for task_id in runnable:
                task = tasks[task_id]
                if task["kind"] == "engine":
                    future = pool.submit(execute_engine, task)
                else:
                    source_result = completed[task["input"]["task_id"]]
                    future = pool.submit(execute_analysis, task, source_result)
                futures[future] = task_id
            for future in as_completed(futures):
                task_id = futures[future]
                completed[task_id] = future.result()
                pending.remove(task_id)

    ordered = [completed[task_id] for task_id in tasks]
    succeeded = sum(item["status"] == "succeeded" for item in ordered)
    failed = sum(item["status"] == "failed" for item in ordered)
    skipped_count = sum(item["status"] == "skipped" for item in ordered)
    artifact_skip_count = sum(len(item.get("skipped", [])) for item in ordered)
    artifact_error_count = sum(len(item.get("artifact_errors", [])) for item in ordered)
    status = (
        "succeeded"
        if failed == 0 and skipped_count == 0 and artifact_skip_count == 0 and artifact_error_count == 0
        else ("partial_failure" if succeeded else "failed")
    )
    return json.loads(_canonical_json({
        "schema": WORKFLOW_RESULT_SCHEMA,
        "schema_version": WORKFLOW_RESULT_SCHEMA_VERSION,
        "workflow": normalized["workflow"],
        "status": status,
        "execution": {
            "mode": "dependency_dag",
            "requested_workers": requested_workers,
            "effective_workers": max_workers,
            "task_count": len(ordered),
            "succeeded_tasks": succeeded,
            "failed_tasks": failed,
            "skipped_tasks": skipped_count,
            "artifact_skipped_count": artifact_skip_count,
            "artifact_error_count": artifact_error_count,
            "started_at_utc": started_at,
            "finished_at_utc": _utc_now(),
            "duration_seconds": round(time.perf_counter() - workflow_clock, 6),
        },
        "provenance": {
            "input_sha256": input_sha256,
            "input_schema": WORKFLOW_SCHEMA,
            "input_schema_version": WORKFLOW_SCHEMA_VERSION,
            "task_order": list(tasks),
            "dependencies": {
                task_id: task["depends_on"] for task_id, task in tasks.items()
            },
            "input_manifest": normalized,
        },
        "runtime": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "operating_system": platform.system(),
            "machine": platform.machine(),
        },
        "tasks": ordered,
        "scientific_scope": {
            "typed_artifact_inputs": True,
            "physical_coupling_implied": False,
            "note": (
                "This DAG schedules tasks using explicit task dependencies and typed "
                "artifact references. The supported analysis node consumes a QALC Core "
                "Hamiltonian artifact; it does not imply that separate physics engines "
                "are physically coupled or interchangeable."
            ),
        },
    }))


__all__ = [
    "WORKFLOW_SCHEMA",
    "WORKFLOW_SCHEMA_VERSION",
    "WORKFLOW_RESULT_SCHEMA",
    "WORKFLOW_RESULT_SCHEMA_VERSION",
    "MAX_WORKFLOW_TASKS",
    "MAX_WORKFLOW_WORKERS",
    "run_research_workflow",
]
