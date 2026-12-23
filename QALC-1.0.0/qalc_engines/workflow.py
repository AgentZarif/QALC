"""Reproducible orchestration for multi-engine QALC experiments.

Schema v1 runs independent engine tasks concurrently and collects their
native-preserving result envelopes into one reproducible report. It does not
imply physical coupling or task-to-task dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import product
import copy
import hashlib
import json
import math
import platform
import re
import threading
import time
from typing import Any

from .registry import EngineError, canonical_engine_id
from .runner import run_engine_in_workflow
from .result_status import native_execution_halt_message

EXPERIMENT_SCHEMA = "qalc.experiment"
EXPERIMENT_SCHEMA_VERSION = 1
EXPERIMENT_RESULT_SCHEMA = "qalc.experiment-run-result"
EXPERIMENT_RESULT_SCHEMA_VERSION = 1
MAX_EXPERIMENT_TASKS = 16
MAX_EXPERIMENT_WORKERS = 4
_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _assert_strict_json_shape(value: Any, label: str = "experiment") -> None:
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
        raise EngineError(f"experiment must contain strict JSON-compatible values: {exc}") from exc


def _require_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise EngineError(f"{label} must be a JSON object")
    if any(not isinstance(key, str) for key in value):
        raise EngineError(f"{label} object keys must be strings")
    return dict(value)


def _set_json_pointer(document: Any, pointer: str, value: Any) -> None:
    """Replace an existing value addressed by an RFC 6901-style JSON Pointer."""
    if not isinstance(pointer, str) or not pointer.startswith("/") or pointer == "/":
        raise EngineError("sweep parameter keys must be non-empty JSON Pointers beginning with '/'")
    raw_tokens = pointer[1:].split("/")
    if any(re.search(r"~(?:[^01]|$)", token) for token in raw_tokens):
        raise EngineError(f"sweep parameter {pointer!r} contains an invalid JSON Pointer escape")
    tokens = [token.replace("~1", "/").replace("~0", "~") for token in raw_tokens]
    current = document
    for token in tokens[:-1]:
        if isinstance(current, dict) and token in current:
            current = current[token]
        elif isinstance(current, list):
            if not token.isdigit() or str(int(token)) != token or int(token) >= len(current):
                raise EngineError(f"sweep parameter {pointer!r} refers to a missing array element")
            current = current[int(token)]
        else:
            raise EngineError(f"sweep parameter {pointer!r} traverses a missing or non-container value")
    final = tokens[-1]
    if isinstance(current, dict) and final in current:
        current[final] = value
    elif isinstance(current, list):
        if not final.isdigit() or str(int(final)) != final or int(final) >= len(current):
            raise EngineError(f"sweep parameter {pointer!r} refers to a missing array element")
        current[int(final)] = value
    else:
        raise EngineError(f"sweep parameter {pointer!r} targets a missing field or invalid object field/array element")


def _validate_experiment(request: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    payload = _require_object(request, "experiment request")
    allowed = {"schema", "schema_version", "experiment", "execution", "tasks"}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise EngineError(f"unsupported experiment request fields: {', '.join(unknown)}")
    if payload.get("schema") != EXPERIMENT_SCHEMA:
        raise EngineError(f"schema must be {EXPERIMENT_SCHEMA!r}")
    if payload.get("schema_version") != EXPERIMENT_SCHEMA_VERSION:
        raise EngineError(f"schema_version must be {EXPERIMENT_SCHEMA_VERSION}")

    metadata = _require_object(payload.get("experiment", {}), "experiment metadata")
    metadata_unknown = sorted(set(metadata) - {"id", "title", "description", "tags"})
    if metadata_unknown:
        raise EngineError(f"unsupported experiment metadata fields: {', '.join(metadata_unknown)}")
    experiment_id = metadata.get("id", "experiment")
    if not isinstance(experiment_id, str) or not _TASK_ID.fullmatch(experiment_id):
        raise EngineError("experiment.id must be a valid 1–64 character identifier")
    title = metadata.get("title", experiment_id)
    if not isinstance(title, str) or not title.strip():
        raise EngineError("experiment.title must be a non-empty string")
    description = metadata.get("description", "")
    if not isinstance(description, str):
        raise EngineError("experiment.description must be a string")
    tags = metadata.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise EngineError("experiment.tags must be an array of strings")

    execution = _require_object(payload.get("execution", {}), "execution settings")
    execution_unknown = sorted(set(execution) - {"max_workers"})
    if execution_unknown:
        raise EngineError(f"unsupported execution settings: {', '.join(execution_unknown)}")
    requested_workers = execution.get("max_workers", 2)
    if isinstance(requested_workers, bool) or not isinstance(requested_workers, int):
        raise EngineError("execution.max_workers must be an integer")
    if not 1 <= requested_workers <= MAX_EXPERIMENT_WORKERS:
        raise EngineError(f"execution.max_workers must be between 1 and {MAX_EXPERIMENT_WORKERS}")

    raw_tasks = payload.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise EngineError("tasks must be a non-empty array")
    if len(raw_tasks) > MAX_EXPERIMENT_TASKS:
        raise EngineError(f"an experiment may contain at most {MAX_EXPERIMENT_TASKS} tasks")

    tasks: list[dict[str, Any]] = []
    normalized_tasks: list[dict[str, Any]] = []
    identifiers: set[str] = set()
    base_identifiers: set[str] = set()
    for index, raw_task in enumerate(raw_tasks):
        task = _require_object(raw_task, f"tasks[{index}]")
        unknown_task_fields = sorted(set(task) - {"id", "engine", "config", "sweep"})
        if unknown_task_fields:
            raise EngineError(f"tasks[{index}] has unsupported fields: {', '.join(unknown_task_fields)}")
        task_id = task.get("id")
        if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
            raise EngineError(f"tasks[{index}].id must be a valid 1–64 character identifier")
        if task_id in base_identifiers:
            raise EngineError(f"duplicate task id (duplicate base task id): {task_id!r}")
        base_identifiers.add(task_id)
        engine_id = canonical_engine_id(task.get("engine"))
        config = _require_object(task.get("config"), f"tasks[{index}].config")
        config = json.loads(_canonical_json(config))

        if "sweep" not in task:
            sweep_parameters: dict[str, list[Any]] = {}
        else:
            sweep_object = _require_object(task["sweep"], f"tasks[{index}].sweep")
            if not sweep_object:
                raise EngineError(f"tasks[{index}].sweep must contain at least one parameter axis")
            sweep_parameters = {}
            if not all(isinstance(pointer, str) for pointer in sweep_object):
                raise EngineError(f"tasks[{index}].sweep keys must be JSON Pointer strings")
            for pointer in sorted(sweep_object):
                values = sweep_object[pointer]
                if not isinstance(values, list) or not values:
                    raise EngineError(f"sweep axis {pointer!r} must be a non-empty array")
                clean_values = []
                for value in values:
                    if value is not None and not isinstance(value, (str, int, float, bool)):
                        raise EngineError(f"sweep axis {pointer!r} values must be JSON scalars")
                    _canonical_json(value)
                    clean_values.append(value)
                sweep_parameters[pointer] = clean_values
            if len(task_id) > 59:
                raise EngineError("task id must be at most 59 characters when a sweep suffix is added")

        manifest_task = {"id": task_id, "engine": engine_id, "config": config}
        if sweep_parameters:
            manifest_task["sweep"] = sweep_parameters
        normalized_tasks.append(manifest_task)

        axes = list(sweep_parameters.items())
        combinations = product(*(values for _, values in axes)) if axes else [()]
        for variant_index, combination in enumerate(combinations, start=1):
            sweep_values = {axes[i][0]: combination[i] for i in range(len(axes))}
            variant_config = copy.deepcopy(config)
            for pointer, value in sweep_values.items():
                _set_json_pointer(variant_config, pointer, value)
            variant_id = f"{task_id}-{variant_index:04d}" if axes else task_id
            if variant_id in identifiers:
                raise EngineError(f"duplicate expanded task id: {variant_id!r}")
            identifiers.add(variant_id)
            expanded = {"id": variant_id, "engine": engine_id, "config": variant_config}
            if sweep_values:
                expanded["sweep_values"] = sweep_values
            tasks.append(expanded)
            if len(tasks) > MAX_EXPERIMENT_TASKS:
                raise EngineError(f"an experiment may expand to at most {MAX_EXPERIMENT_TASKS} tasks")

    normalized = {
        "schema": EXPERIMENT_SCHEMA,
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "experiment": {
            "id": experiment_id, "title": title,
            "description": description, "tags": tags,
        },
        "execution": {"max_workers": requested_workers},
        "tasks": normalized_tasks,
    }
    return normalized, tasks, requested_workers


def run_experiment(request: Mapping[str, Any]) -> dict[str, Any]:
    """Execute independent engine tasks concurrently in a bounded thread pool.

    Task failures are captured in the report and do not discard successful
    results from other tasks. Results are returned in manifest order.
    """
    normalized, tasks, requested_workers = _validate_experiment(request)
    input_json = _canonical_json(normalized)
    input_sha256 = hashlib.sha256(input_json.encode("utf-8")).hexdigest()
    started_at = _utc_now()
    experiment_clock = time.perf_counter()
    effective_workers = min(requested_workers, len(tasks))
    lock = threading.Lock()
    active_tasks = 0
    maximum_active_tasks = 0

    def execute(task: dict[str, Any]) -> dict[str, Any]:
        nonlocal active_tasks, maximum_active_tasks
        started = _utc_now()
        task_clock = time.perf_counter()
        with lock:
            active_tasks += 1
            maximum_active_tasks = max(maximum_active_tasks, active_tasks)
        task_config_json = _canonical_json(task["config"])
        task_config_sha256 = hashlib.sha256(task_config_json.encode("utf-8")).hexdigest()
        try:
            native_envelope = run_engine_in_workflow(task["engine"], task["config"])
            result_json = _canonical_json(native_envelope)
            engine_info = native_envelope.get("engine", {})
            engine_version = engine_info.get("version") if isinstance(engine_info, Mapping) else None
            halt_message = native_execution_halt_message(native_envelope)
            record = {
                "task_id": task["id"],
                "engine_id": task["engine"],
                "status": "failed" if halt_message is not None else "succeeded",
                "config_sha256": task_config_sha256,
                "started_at_utc": started,
                "finished_at_utc": _utc_now(),
                "duration_seconds": round(time.perf_counter() - task_clock, 6),
                "result_sha256": hashlib.sha256(result_json.encode("utf-8")).hexdigest(),
                "result": native_envelope,
            }
            if halt_message is not None:
                record["error"] = {
                    "type": "EngineExecutionHalted",
                    "message": halt_message,
                }
            if "sweep_values" in task:
                record["sweep_values"] = task["sweep_values"]
            if isinstance(engine_version, str):
                record["engine_version"] = engine_version
            return record
        except Exception as exc:
            record = {
                "task_id": task["id"],
                "engine_id": task["engine"],
                "status": "failed",
                "config_sha256": task_config_sha256,
                "started_at_utc": started,
                "finished_at_utc": _utc_now(),
                "duration_seconds": round(time.perf_counter() - task_clock, 6),
                "error": {"type": type(exc).__name__, "message": str(exc)[:2000]},
            }
            if "sweep_values" in task:
                record["sweep_values"] = task["sweep_values"]
            return record
        finally:
            with lock:
                active_tasks -= 1

    completed: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=effective_workers, thread_name_prefix="qalc-engine") as pool:
        futures = {pool.submit(execute, task): task["id"] for task in tasks}
        for future in as_completed(futures):
            task_id = futures[future]
            completed[task_id] = future.result()

    ordered_results = [completed[task["id"]] for task in tasks]
    successes = sum(item["status"] == "succeeded" for item in ordered_results)
    failures = len(ordered_results) - successes
    status = "succeeded" if failures == 0 else ("partial_failure" if successes else "failed")
    result = {
        "schema": EXPERIMENT_RESULT_SCHEMA,
        "schema_version": EXPERIMENT_RESULT_SCHEMA_VERSION,
        "experiment": normalized["experiment"],
        "status": status,
        "execution": {
            "mode": "bounded_thread_pool",
            "requested_workers": requested_workers,
            "effective_workers": effective_workers,
            "maximum_active_tasks_observed": maximum_active_tasks,
            "task_count": len(tasks),
            "succeeded_tasks": successes,
            "failed_tasks": failures,
            "started_at_utc": started_at,
            "finished_at_utc": _utc_now(),
            "duration_seconds": round(time.perf_counter() - experiment_clock, 6),
        },
        "provenance": {
            "input_sha256": input_sha256,
            "input_schema": EXPERIMENT_SCHEMA,
            "input_schema_version": EXPERIMENT_SCHEMA_VERSION,
            "task_order": [task["id"] for task in tasks],
            "input_manifest": normalized,
        },
        "runtime": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "operating_system": platform.system(),
            "machine": platform.machine(),
        },
        "tasks": ordered_results,
        "scientific_scope": {
            "tasks_are_independent": True,
            "physical_coupling_implied": False,
            "note": (
                "Schema v1 runs independent engine tasks in one experiment. "
                "Cross-engine dependencies and physical coupling require explicitly "
                "typed adapters and are not inferred."
            ),
        },
    }
    return json.loads(_canonical_json(result))


__all__ = [
    "EXPERIMENT_SCHEMA", "EXPERIMENT_SCHEMA_VERSION",
    "EXPERIMENT_RESULT_SCHEMA", "EXPERIMENT_RESULT_SCHEMA_VERSION",
    "MAX_EXPERIMENT_TASKS", "MAX_EXPERIMENT_WORKERS", "run_experiment",
]
