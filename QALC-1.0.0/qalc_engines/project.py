"""Portable local research-project workspace for QALC experiments and artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from threading import RLock
from typing import Any

from .artifact_store import ArtifactStore, ArtifactStoreError
from .artifacts import artifact_sha256
from .ingestion import ingest_experiment_artifacts
from .locking import InterprocessLockError, interprocess_file_lock

PROJECT_SCHEMA = "qalc.research-project"
PROJECT_SCHEMA_VERSION = 1
_PROJECT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PROJECT_LOCK = RLock()
_PROJECT_LOCK_FILENAME = ".qalc-project.lock"


class ProjectError(ValueError):
    """Raised for invalid project manifests or unsafe workspace operations."""


@contextmanager
def _project_guard(root: str | Path):
    """Serialize project writers across threads and cooperating local processes."""
    path = Path(root).expanduser()
    with _PROJECT_LOCK:
        if path.is_symlink():
            raise ProjectError("project root must not be a symlink")
        if not path.is_dir():
            raise ProjectError("project root must be an existing directory")
        try:
            with interprocess_file_lock(path / _PROJECT_LOCK_FILENAME):
                yield
        except InterprocessLockError as exc:
            raise ProjectError(str(exc)) from exc


def _canonical_json(value: Any) -> str:
    def check(item: Any, label: str = "value") -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise ProjectError(f"{label} contains a non-string JSON key")
                check(child, f"{label}.{key}")
        elif isinstance(item, list):
            for index, child in enumerate(item):
                check(child, f"{label}[{index}]")
        elif item is None or isinstance(item, (str, bool, int)):
            return
        elif isinstance(item, float):
            import math
            if not math.isfinite(item):
                raise ProjectError(f"{label} contains a non-finite number")
        else:
            raise ProjectError(f"{label} contains a non-JSON value ({type(item).__name__})")

    check(value)
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ProjectError(f"value is not strict JSON: {exc}") from exc


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ProjectError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _timestamp(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProjectError(f"{label} must be a non-empty UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ProjectError(f"{label} must be an ISO 8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ProjectError(f"{label} must use UTC")
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_contains_expected_fields(actual: Any, expected: Any) -> bool:
    """Compare submitted configuration fields against an engine-normalized record."""
    if isinstance(expected, Mapping):
        return (
            isinstance(actual, Mapping)
            and all(
                key in actual and _json_contains_expected_fields(actual[key], value)
                for key, value in expected.items()
            )
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(
                _json_contains_expected_fields(actual_item, expected_item)
                for actual_item, expected_item in zip(actual, expected)
            )
        )
    return actual == expected


def _verify_workflow_analysis_specification(
    task: Mapping[str, Any],
    manifest_task: Mapping[str, Any],
) -> None:
    """Tie the completed analysis task and residual gate to its authored node."""
    task_id = task.get("task_id", "<unknown>")
    if task.get("kind") != "analysis" or manifest_task.get("kind") != "analysis":
        raise ProjectError(f"workflow task {task_id!r} analysis specification has the wrong kind")
    if task.get("operation") != manifest_task.get("operation"):
        raise ProjectError(f"workflow task {task_id!r} operation does not match its input")
    actual_input = task.get("input")
    expected_input = manifest_task.get("input")
    if not isinstance(actual_input, Mapping) or not isinstance(expected_input, Mapping):
        raise ProjectError(f"workflow task {task_id!r} analysis input specification is missing")
    if (
        actual_input.get("task_id") != expected_input.get("task_id")
        or actual_input.get("artifact_type") != expected_input.get("artifact_type")
    ):
        raise ProjectError(
            f"workflow task {task_id!r} analysis input specification does not match its input manifest"
        )
    requested_tolerance = manifest_task.get("tolerance", 1e-10)
    if (
        isinstance(requested_tolerance, bool)
        or not isinstance(requested_tolerance, (int, float))
        or not (0 < float(requested_tolerance) < float("inf"))
    ):
        raise ProjectError(f"workflow task {task_id!r} manifest tolerance is invalid")
    validation = task.get("validation")
    if not isinstance(validation, Mapping):
        raise ProjectError(f"workflow task {task_id!r} analysis validation record is missing")
    actual_tolerance = validation.get("requested_tolerance")
    if (
        isinstance(actual_tolerance, bool)
        or not isinstance(actual_tolerance, (int, float))
        or float(actual_tolerance) != float(requested_tolerance)
    ):
        raise ProjectError(
            f"workflow task {task_id!r} requested tolerance does not match its input manifest"
        )
    if validation.get("status") != "passed":
        raise ProjectError(f"workflow task {task_id!r} has no passed numerical validation record")


def _verify_workflow_analysis_artifact_lineage(
    task: Mapping[str, Any],
    parent_artifact: Mapping[str, Any],
) -> None:
    """Require each diagonalization output to name the exact consumed parent."""
    task_id = task.get("task_id", "<unknown>")
    outputs = task.get("artifacts")
    if not isinstance(outputs, list):
        raise ProjectError(f"analysis task {task_id!r} outputs must be an array")
    expected_types = {"qalc.spectrum", "qalc.eigensystem"}
    actual_types = {
        item.get("artifact_type")
        for item in outputs if isinstance(item, Mapping)
    }
    if actual_types != expected_types or len(outputs) != len(expected_types):
        raise ProjectError(
            f"analysis task {task_id!r} must publish exactly one spectrum and one eigensystem"
        )
    parent_id = parent_artifact.get("artifact_id")
    parent_hash = artifact_sha256(parent_artifact)
    for item in outputs:
        if not isinstance(item, Mapping) or not isinstance(item.get("artifact"), Mapping):
            raise ProjectError(f"analysis task {task_id!r} contains an invalid output artifact")
        artifact = item["artifact"]
        provenance = artifact.get("provenance")
        if not isinstance(provenance, Mapping):
            raise ProjectError(f"analysis output {artifact.get('artifact_id')!r} has no provenance")
        if provenance.get("parent_artifact_ids") != [parent_id]:
            raise ProjectError(
                f"analysis output {artifact.get('artifact_id')!r} does not name its exact parent artifact"
            )
        notes = provenance.get("notes")
        if not isinstance(notes, str) or parent_hash not in notes:
            raise ProjectError(
                f"analysis output {artifact.get('artifact_id')!r} does not preserve its parent SHA-256"
            )


def _verify_workflow_engine_provenance(
    engine_result: Mapping[str, Any],
    input_task: Mapping[str, Any],
    task_id: str,
) -> None:
    """Tie an engine result back to the exact engine/config in the workflow input."""
    engine = engine_result.get("engine")
    provenance = engine_result.get("provenance")
    if not isinstance(engine, Mapping) or not isinstance(provenance, Mapping):
        raise ProjectError(f"workflow engine task {task_id!r} has incomplete engine provenance")
    expected_engine = input_task.get("engine")
    if engine.get("id") != expected_engine:
        raise ProjectError(
            f"workflow engine task {task_id!r} engine identity does not match its input"
        )

    if expected_engine in {"qalc-core", "furqan"}:
        normalized_configuration = provenance.get("input_configuration")
        digest = provenance.get("configuration_sha256")
    elif expected_engine == "superatom-ti":
        native = engine_result.get("native_result")
        native_report = native.get("report") if isinstance(native, Mapping) else None
        native_provenance = (
            native_report.get("provenance")
            if isinstance(native_report, Mapping) else None
        )
        if not isinstance(native_provenance, Mapping):
            raise ProjectError(
                f"workflow Superatom task {task_id!r} has no native configuration provenance"
            )
        normalized_configuration = native_provenance.get("input_configuration")
        digest = native_provenance.get("config_sha256")
        if provenance.get("configuration_sha256") != digest:
            raise ProjectError(
                f"workflow Superatom task {task_id!r} adapter/native configuration hashes disagree"
            )
    else:
        raise ProjectError(
            f"workflow task {task_id!r} uses an unsupported engine provenance contract"
        )

    if not isinstance(normalized_configuration, Mapping):
        raise ProjectError(
            f"workflow engine task {task_id!r} does not preserve its normalized input configuration"
        )
    # Match the engine adapters' canonical configuration encoding:
    # json.dumps defaults to ensure_ascii=True in both QALC Core and Superatom.
    engine_canonical_configuration = json.dumps(
        normalized_configuration,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    calculated_digest = hashlib.sha256(
        engine_canonical_configuration.encode("utf-8")
    ).hexdigest()
    if not isinstance(digest, str) or calculated_digest != digest:
        raise ProjectError(
            f"workflow engine task {task_id!r} configuration fingerprint is invalid"
        )
    requested_configuration = input_task.get("config")
    if not isinstance(requested_configuration, Mapping) or not _json_contains_expected_fields(
        normalized_configuration, requested_configuration
    ):
        raise ProjectError(
            f"workflow engine task {task_id!r} normalized configuration does not contain its declared input"
        )


def _validate_workflow_task_record(task: Mapping[str, Any]) -> None:
    """Validate task-state invariants before persisting or trusting a DAG result."""
    task_id = task.get("task_id", "<unknown>")
    kind = task.get("kind")
    status = task.get("status")
    if not isinstance(kind, str) or kind not in {"engine", "analysis"}:
        raise ProjectError(f"workflow task {task_id!r} has an unsupported kind")
    if not isinstance(status, str) or status not in {"succeeded", "failed", "skipped"}:
        raise ProjectError(f"workflow task {task_id!r} has an unsupported status")

    dependencies = task.get("depends_on")
    if (
        not isinstance(dependencies, list)
        or any(not isinstance(item, str) or not item for item in dependencies)
        or len(set(dependencies)) != len(dependencies)
    ):
        raise ProjectError(f"workflow task {task_id!r} has an invalid dependency list")

    if status == "failed":
        error = task.get("error")
        if not isinstance(error, Mapping):
            raise ProjectError(f"failed workflow task {task_id!r} is missing its structured error")
        if (
            not isinstance(error.get("type"), str) or not error["type"].strip()
            or not isinstance(error.get("message"), str) or not error["message"].strip()
        ):
            raise ProjectError(f"failed workflow task {task_id!r} has an invalid error record")
    elif status == "skipped":
        skipped = task.get("skipped")
        if not isinstance(skipped, list) or not skipped:
            raise ProjectError(f"skipped workflow task {task_id!r} must preserve a skip reason")

    if kind == "engine":
        engine_id = task.get("engine_id")
        if not isinstance(engine_id, str) or engine_id not in {"qalc-core", "furqan", "superatom-ti"}:
            raise ProjectError(f"workflow engine task {task_id!r} has an unsupported engine identity")
        engine_result = task.get("engine_result")
        engine_digest = task.get("engine_result_sha256")
        has_result = engine_result is not None
        has_digest = engine_digest is not None
        if has_result != has_digest:
            raise ProjectError(
                f"workflow engine task {task_id!r} must preserve both result and result hash"
            )
        if status == "succeeded" and not has_result:
            raise ProjectError(
                f"succeeded workflow engine task {task_id!r} is missing its preserved result"
            )
        if has_result and not isinstance(engine_result, Mapping):
            raise ProjectError(
                f"workflow engine task {task_id!r} preserved result must be a JSON object"
            )
        if has_digest:
            _digest(engine_digest, f"workflow task {task_id!r}.engine_result_sha256")
    else:
        if task.get("operation") != "diagonalize_hermitian":
            raise ProjectError(f"workflow analysis task {task_id!r} has an unsupported operation")
        if task.get("engine_result") is not None or task.get("engine_result_sha256") is not None:
            raise ProjectError(f"workflow analysis task {task_id!r} cannot contain an engine result")
        if status == "succeeded":
            if not isinstance(task.get("input"), Mapping):
                raise ProjectError(f"succeeded workflow analysis task {task_id!r} is missing its input")
            if not isinstance(task.get("validation"), Mapping):
                raise ProjectError(f"succeeded workflow analysis task {task_id!r} is missing its validation")


def _atomic_write(path: Path, data: bytes) -> None:
    if path.is_symlink():
        raise ProjectError(f"refusing to write through symlink {path.name!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=".qalc-project-", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as temporary:
            temporary_name = temporary.name
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, path)
    except OSError as exc:
        raise ProjectError(f"could not atomically write {path.name!r}: {exc}") from exc
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


def _validate_project_manifest(manifest: Any) -> dict[str, Any]:
    if not isinstance(manifest, Mapping):
        raise ProjectError("project manifest must be a JSON object")
    data = dict(manifest)
    required = {"schema", "schema_version", "project", "layout", "experiments"}
    allowed = required | {"workflows"}
    if required - set(data) or set(data) - allowed:
        raise ProjectError("project manifest has missing or unsupported top-level fields")
    # Additive v1 field: older projects without a workflow index remain readable.
    data.setdefault("workflows", [])
    if data.get("schema") != PROJECT_SCHEMA:
        raise ProjectError(f"project schema must be {PROJECT_SCHEMA!r}")
    if data.get("schema_version") != PROJECT_SCHEMA_VERSION:
        raise ProjectError(f"project schema_version must be {PROJECT_SCHEMA_VERSION}")

    project = data.get("project")
    if not isinstance(project, Mapping):
        raise ProjectError("project manifest.project must be an object")
    project = dict(project)
    if set(project) != {
        "id", "title", "description", "created_at_utc", "updated_at_utc"
    }:
        raise ProjectError("project metadata has missing or unsupported fields")
    project_id = project.get("id")
    if not isinstance(project_id, str) or not _PROJECT_ID.fullmatch(project_id):
        raise ProjectError("project.id must be a valid 1–64 character identifier")
    if not isinstance(project.get("title"), str) or not project["title"].strip():
        raise ProjectError("project.title must be a non-empty string")
    if not isinstance(project.get("description"), str):
        raise ProjectError("project.description must be a string")
    _timestamp(project.get("created_at_utc"), "project.created_at_utc")
    _timestamp(project.get("updated_at_utc"), "project.updated_at_utc")

    layout = data.get("layout")
    legacy_layout = {
        "experiments_directory": "experiments",
        "artifact_store_directory": "artifacts",
    }
    workflow_layout = {**legacy_layout, "workflows_directory": "workflows"}
    if not isinstance(layout, Mapping) or dict(layout) not in (legacy_layout, workflow_layout):
        raise ProjectError("project layout does not match the supported v1 directory contract")
    if data["workflows"] and dict(layout) != workflow_layout:
        raise ProjectError("a project with workflow entries must declare the workflows directory in its layout")

    experiments = data.get("experiments")
    if not isinstance(experiments, list):
        raise ProjectError("project.experiments must be an array")
    seen: set[str] = set()
    entry_fields = {
        "experiment_id", "title", "status", "result_path", "result_sha256",
        "input_sha256", "ingestion_report_path", "ingestion_report_sha256",
        "task_count", "artifact_count", "skipped_count", "error_count",
        "artifact_refs", "added_at_utc",
    }
    for index, value in enumerate(experiments):
        if not isinstance(value, Mapping) or set(value) != entry_fields:
            raise ProjectError(f"project.experiments[{index}] has missing or unsupported fields")
        entry = dict(value)
        experiment_id = entry.get("experiment_id")
        if not isinstance(experiment_id, str) or not _PROJECT_ID.fullmatch(experiment_id):
            raise ProjectError(f"project.experiments[{index}].experiment_id is invalid")
        if experiment_id in seen:
            raise ProjectError(f"project contains duplicate experiment ID {experiment_id!r}")
        seen.add(experiment_id)
        if not isinstance(entry.get("title"), str) or not entry["title"].strip():
            raise ProjectError(f"project.experiments[{index}].title is invalid")
        if not isinstance(entry.get("status"), str) or entry.get("status") not in {"ingested", "partial", "no_artifacts", "failed"}:
            raise ProjectError(f"project.experiments[{index}].status is unsupported")
        expected_result = f"experiments/{experiment_id}/result.json"
        expected_report = f"experiments/{experiment_id}/ingestion.json"
        if entry.get("result_path") != expected_result:
            raise ProjectError(f"project.experiments[{index}].result_path is not canonical")
        if entry.get("ingestion_report_path") != expected_report:
            raise ProjectError(f"project.experiments[{index}].ingestion_report_path is not canonical")
        _digest(entry.get("result_sha256"), f"project.experiments[{index}].result_sha256")
        _digest(entry.get("input_sha256"), f"project.experiments[{index}].input_sha256")
        _digest(entry.get("ingestion_report_sha256"), f"project.experiments[{index}].ingestion_report_sha256")
        for field in ("task_count", "artifact_count", "skipped_count", "error_count"):
            number = entry.get(field)
            if isinstance(number, bool) or not isinstance(number, int) or number < 0:
                raise ProjectError(f"project.experiments[{index}].{field} must be a non-negative integer")
        _timestamp(entry.get("added_at_utc"), f"project.experiments[{index}].added_at_utc")
        refs = entry.get("artifact_refs")
        if not isinstance(refs, list):
            raise ProjectError(f"project.experiments[{index}].artifact_refs must be an array")
        seen_hashes: set[str] = set()
        for ref_index, ref_value in enumerate(refs):
            if not isinstance(ref_value, Mapping) or set(ref_value) != {
                "sha256", "artifact_id", "artifact_type", "task_id", "engine_id"
            }:
                raise ProjectError(
                    f"project.experiments[{index}].artifact_refs[{ref_index}] is invalid"
                )
            ref = dict(ref_value)
            digest = _digest(ref.get("sha256"), "artifact reference sha256")
            if digest in seen_hashes:
                raise ProjectError(f"project experiment contains duplicate artifact hash {digest}")
            seen_hashes.add(digest)
            for field in ("artifact_id", "artifact_type", "task_id", "engine_id"):
                if not isinstance(ref.get(field), str) or not ref[field].strip():
                    raise ProjectError(f"artifact reference {field} must be a non-empty string")
    workflows = data.get("workflows")
    if not isinstance(workflows, list):
        raise ProjectError("project.workflows must be an array")
    workflow_ids: set[str] = set()
    workflow_entry_fields = {
        "workflow_id", "title", "status", "result_path", "result_sha256",
        "input_sha256", "task_count", "succeeded_tasks", "failed_tasks",
        "skipped_tasks", "artifact_skipped_count", "artifact_error_count",
        "artifact_refs", "added_at_utc",
    }
    artifact_ref_fields = {
        "sha256", "artifact_id", "artifact_type", "task_id", "producer"
    }
    for index, value in enumerate(workflows):
        if not isinstance(value, Mapping) or set(value) != workflow_entry_fields:
            raise ProjectError(f"project.workflows[{index}] has missing or unsupported fields")
        entry = dict(value)
        workflow_id = entry.get("workflow_id")
        if not isinstance(workflow_id, str) or not _PROJECT_ID.fullmatch(workflow_id):
            raise ProjectError(f"project.workflows[{index}].workflow_id is invalid")
        if workflow_id in workflow_ids:
            raise ProjectError(f"project contains duplicate workflow ID {workflow_id!r}")
        workflow_ids.add(workflow_id)
        if not isinstance(entry.get("title"), str) or not entry["title"].strip():
            raise ProjectError(f"project.workflows[{index}].title is invalid")
        if not isinstance(entry.get("status"), str) or entry.get("status") not in {"succeeded", "partial_failure", "failed"}:
            raise ProjectError(f"project.workflows[{index}].status is unsupported")
        expected_path = f"workflows/{workflow_id}/result.json"
        if entry.get("result_path") != expected_path:
            raise ProjectError(f"project.workflows[{index}].result_path is not canonical")
        _digest(entry.get("result_sha256"), f"project.workflows[{index}].result_sha256")
        _digest(entry.get("input_sha256"), f"project.workflows[{index}].input_sha256")
        for field in (
            "task_count", "succeeded_tasks", "failed_tasks", "skipped_tasks",
            "artifact_skipped_count", "artifact_error_count",
        ):
            number = entry.get(field)
            if isinstance(number, bool) or not isinstance(number, int) or number < 0:
                raise ProjectError(f"project.workflows[{index}].{field} must be a non-negative integer")
        _timestamp(entry.get("added_at_utc"), f"project.workflows[{index}].added_at_utc")
        refs = entry.get("artifact_refs")
        if not isinstance(refs, list):
            raise ProjectError(f"project.workflows[{index}].artifact_refs must be an array")
        seen_workflow_hashes: set[str] = set()
        for ref_index, ref_value in enumerate(refs):
            if not isinstance(ref_value, Mapping) or set(ref_value) != artifact_ref_fields:
                raise ProjectError(
                    f"project.workflows[{index}].artifact_refs[{ref_index}] is invalid"
                )
            artifact_ref = dict(ref_value)
            digest = _digest(artifact_ref.get("sha256"), "workflow artifact reference sha256")
            if digest in seen_workflow_hashes:
                raise ProjectError(
                    f"project workflow contains duplicate artifact hash {digest}"
                )
            seen_workflow_hashes.add(digest)
            for field in ("artifact_id", "artifact_type", "task_id", "producer"):
                if not isinstance(artifact_ref.get(field), str) or not artifact_ref[field].strip():
                    raise ProjectError(
                        f"workflow artifact reference {field} must be a non-empty string"
                    )

    return data


class ProjectWorkspace:
    """A portable project directory containing experiment records and artifacts.

    The workspace v1 manifest is local and uses a cooperative OS-level writer lock.
    Its content-addressed artifact directory uses ArtifactStore's v1 contract.
    """

    manifest_name = "qalc-project.json"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser()
        self.manifest_path = self.root / self.manifest_name
        self.experiments_path = self.root / "experiments"
        self.workflows_path = self.root / "workflows"
        self.artifacts_path = self.root / "artifacts"
        self.store = ArtifactStore(self.artifacts_path)

    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        project_id: str,
        title: str,
        description: str = "",
    ) -> "ProjectWorkspace":
        workspace = cls(root)
        if workspace.root.is_symlink():
            raise ProjectError("project root must not be a symlink")
        try:
            workspace.root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ProjectError(f"could not initialize project directory: {exc}") from exc
        with _project_guard(workspace.root):
            return cls._create_unlocked(
                workspace.root,
                project_id=project_id,
                title=title,
                description=description,
            )

    @classmethod
    def _create_unlocked(
        cls,
        root: str | Path,
        *,
        project_id: str,
        title: str,
        description: str = "",
    ) -> "ProjectWorkspace":
        workspace = cls(root)
        if workspace.root.is_symlink():
            raise ProjectError("project root must not be a symlink")
        if not isinstance(project_id, str) or not _PROJECT_ID.fullmatch(project_id):
            raise ProjectError("project_id must be a valid 1–64 character identifier")
        if not isinstance(title, str) or not title.strip():
            raise ProjectError("project title must be a non-empty string")
        if not isinstance(description, str):
            raise ProjectError("project description must be a string")
        if workspace.manifest_path.exists() or workspace.manifest_path.is_symlink():
            raise ProjectError("a QALC project already exists at this location")
        try:
            workspace.root.mkdir(parents=True, exist_ok=True)
            workspace.experiments_path.mkdir(exist_ok=True)
            workspace.workflows_path.mkdir(exist_ok=True)
            workspace.artifacts_path.mkdir(exist_ok=True)
        except OSError as exc:
            raise ProjectError(f"could not initialize project directory: {exc}") from exc
        now = _utc_now()
        manifest = {
            "schema": PROJECT_SCHEMA,
            "schema_version": PROJECT_SCHEMA_VERSION,
            "project": {
                "id": project_id,
                "title": title.strip(),
                "description": description,
                "created_at_utc": now,
                "updated_at_utc": now,
            },
            "layout": {
                "experiments_directory": "experiments",
                "artifact_store_directory": "artifacts",
                "workflows_directory": "workflows",
            },
            "experiments": [],
            "workflows": [],
        }
        workspace._write_manifest(_validate_project_manifest(manifest))
        return workspace

    @classmethod
    def open(cls, root: str | Path) -> "ProjectWorkspace":
        workspace = cls(root)
        if workspace.root.is_symlink():
            raise ProjectError("project root must not be a symlink")
        workspace._read_manifest()
        return workspace

    def _safe_path(self, relative: str) -> Path:
        if not isinstance(relative, str) or not relative:
            raise ProjectError("project file path must be a non-empty relative path")
        pure = PurePosixPath(relative)
        if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
            raise ProjectError("project file path must remain within the project root")
        candidate = self.root.joinpath(*pure.parts)
        root_resolved = self.root.resolve()
        current = self.root
        for part in pure.parts:
            current = current / part
            if current.is_symlink():
                raise ProjectError(f"project path contains a symlink: {relative!r}")
        resolved = candidate.resolve()
        if resolved != root_resolved and root_resolved not in resolved.parents:
            raise ProjectError("project file path escapes the project root")
        return candidate

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        validated = _validate_project_manifest(manifest)
        _atomic_write(
            self.manifest_path,
            _canonical_json(validated).encode("utf-8"),
        )

    def _read_manifest(self) -> dict[str, Any]:
        if self.root.is_symlink():
            raise ProjectError("project root must not be a symlink")
        if self.manifest_path.is_symlink():
            raise ProjectError("project manifest must not be a symlink")
        try:
            value = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ProjectError(f"could not read QALC project manifest: {exc}") from exc
        return _validate_project_manifest(value)

    def add_experiment_result(self, result: Mapping[str, Any]) -> dict[str, Any]:
        """Preserve one experiment result and ingest its supported artifacts."""
        with _project_guard(self.root):
            return self._add_experiment_result_unlocked(result)

    def _add_experiment_result_unlocked(
        self, result: Mapping[str, Any]
    ) -> dict[str, Any]:
        data = _validate_project_manifest(self._read_manifest())
        experiment = result.get("experiment") if isinstance(result, Mapping) else None
        if not isinstance(experiment, Mapping):
            raise ProjectError("experiment result must contain an experiment metadata object")
        experiment_id = experiment.get("id")
        if not isinstance(experiment_id, str) or not _PROJECT_ID.fullmatch(experiment_id):
            raise ProjectError("experiment.id must be a valid 1–64 character identifier")
        title = experiment.get("title")
        if not isinstance(title, str) or not title.strip():
            title = experiment_id
        if any(item["experiment_id"] == experiment_id for item in data["experiments"]):
            raise ProjectError(f"experiment {experiment_id!r} is already part of this project")

        result_value = dict(result)
        result_bytes = _canonical_json(result_value).encode("utf-8")
        result_sha256 = hashlib.sha256(result_bytes).hexdigest()
        input_sha256 = result_value.get("provenance", {}).get("input_sha256")
        if not isinstance(input_sha256, str) or not _SHA256.fullmatch(input_sha256):
            raise ProjectError("experiment result must include a valid input manifest SHA-256")

        # Ingestion validates all source hashes and stores only explicitly supported
        # native outputs. Any failure leaves an unreferenced file/object that verify()
        # can identify; the project manifest is updated only after both JSON files
        # have been committed.
        ingestion = ingest_experiment_artifacts(result_value, self.store)
        report_bytes = _canonical_json(ingestion).encode("utf-8")
        report_sha256 = hashlib.sha256(report_bytes).hexdigest()
        result_relative = f"experiments/{experiment_id}/result.json"
        report_relative = f"experiments/{experiment_id}/ingestion.json"
        result_path = self._safe_path(result_relative)
        report_path = self._safe_path(report_relative)
        if result_path.exists() or report_path.exists():
            raise ProjectError(
                f"experiment directory for {experiment_id!r} already contains files"
            )
        _atomic_write(result_path, result_bytes)
        _atomic_write(report_path, report_bytes)

        artifact_refs = [
            {
                "sha256": entry["sha256"],
                "artifact_id": entry["artifact_id"],
                "artifact_type": entry["artifact_type"],
                "task_id": entry["task_id"],
                "engine_id": entry["engine_id"],
            }
            for entry in ingestion["artifacts"]
        ]
        task_count = ingestion["summary"]["task_count"]
        new_entry = {
            "experiment_id": experiment_id,
            "title": title.strip(),
            "status": ingestion["status"],
            "result_path": result_relative,
            "result_sha256": result_sha256,
            "input_sha256": input_sha256,
            "ingestion_report_path": report_relative,
            "ingestion_report_sha256": report_sha256,
            "task_count": task_count,
            "artifact_count": ingestion["summary"]["artifact_count"],
            "skipped_count": ingestion["summary"]["skipped_count"],
            "error_count": ingestion["summary"]["error_count"],
            "artifact_refs": artifact_refs,
            "added_at_utc": _utc_now(),
        }
        data["experiments"].append(new_entry)
        data["experiments"].sort(key=lambda item: item["experiment_id"])
        data["project"]["updated_at_utc"] = _utc_now()
        self._write_manifest(data)
        return {
            "status": "added",
            "project_id": data["project"]["id"],
            "experiment_id": experiment_id,
            "experiment_status": ingestion["status"],
            "result_sha256": result_sha256,
            "ingestion_report_sha256": report_sha256,
            "artifact_count": len(artifact_refs),
            "skipped_count": ingestion["summary"]["skipped_count"],
            "error_count": ingestion["summary"]["error_count"],
        }

    def add_workflow_result(self, result: Mapping[str, Any]) -> dict[str, Any]:
        """Preserve a dependency-aware workflow result and store all typed outputs."""
        with _project_guard(self.root):
            return self._add_workflow_result_unlocked(result)

    def _add_workflow_result_unlocked(
        self, result: Mapping[str, Any]
    ) -> dict[str, Any]:
        data = _validate_project_manifest(self._read_manifest())
        result_value = dict(result) if isinstance(result, Mapping) else None
        if result_value is None:
            raise ProjectError("workflow result must be a JSON object")
        result_bytes = _canonical_json(result_value).encode("utf-8")
        if (
            result_value.get("schema") != "qalc.workflow-run-result"
            or result_value.get("schema_version") != 1
        ):
            raise ProjectError(
                "workflow result must use qalc.workflow-run-result schema version 1"
            )

        workflow_metadata = result_value.get("workflow")
        if not isinstance(workflow_metadata, Mapping):
            raise ProjectError("workflow result must contain workflow metadata")
        workflow_id = workflow_metadata.get("id")
        if not isinstance(workflow_id, str) or not _PROJECT_ID.fullmatch(workflow_id):
            raise ProjectError("workflow.id must be a valid 1–64 character identifier")
        title = workflow_metadata.get("title")
        if not isinstance(title, str) or not title.strip():
            title = workflow_id
        if any(item["workflow_id"] == workflow_id for item in data["workflows"]):
            raise ProjectError(f"workflow {workflow_id!r} is already part of this project")
        result_relative = f"workflows/{workflow_id}/result.json"
        result_path = self._safe_path(result_relative)
        if result_path.exists():
            raise ProjectError(f"workflow directory for {workflow_id!r} already contains a result")

        provenance = result_value.get("provenance")
        if not isinstance(provenance, Mapping):
            raise ProjectError("workflow result must preserve provenance metadata")
        input_manifest = provenance.get("input_manifest")
        if not isinstance(input_manifest, Mapping):
            raise ProjectError("workflow result must preserve its complete input manifest")
        input_sha256 = provenance.get("input_sha256")
        if not isinstance(input_sha256, str) or not _SHA256.fullmatch(input_sha256):
            raise ProjectError("workflow result must include an input-manifest SHA-256")
        calculated_input_hash = hashlib.sha256(
            _canonical_json(input_manifest).encode("utf-8")
        ).hexdigest()
        if calculated_input_hash != input_sha256:
            raise ProjectError("workflow input manifest fingerprint does not match its preserved input")
        if (
            input_manifest.get("schema") != "qalc.workflow"
            or input_manifest.get("schema_version") != 1
            or input_manifest.get("workflow") != dict(workflow_metadata)
        ):
            raise ProjectError("workflow metadata does not match the preserved input manifest")

        tasks = result_value.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ProjectError("workflow result tasks must be a non-empty array")
        task_ids = [task.get("task_id") if isinstance(task, Mapping) else None for task in tasks]
        if not all(isinstance(task_id, str) and task_id for task_id in task_ids):
            raise ProjectError("every workflow result task must have a task_id")
        if len(set(task_ids)) != len(task_ids):
            raise ProjectError("workflow result contains duplicate task IDs")
        if provenance.get("task_order") != task_ids:
            raise ProjectError("workflow task order does not match the preserved result records")
        manifest_tasks = input_manifest.get("tasks")
        if not isinstance(manifest_tasks, list):
            raise ProjectError("workflow input manifest tasks must be an array")
        manifest_ids = [
            task.get("id") if isinstance(task, Mapping) else None
            for task in manifest_tasks
        ]
        if manifest_ids != task_ids:
            raise ProjectError("workflow result task IDs do not match the preserved input manifest")
        manifest_task_index = {
            task["id"]: task for task in manifest_tasks if isinstance(task, Mapping)
        }
        dependencies = provenance.get("dependencies")
        if not isinstance(dependencies, Mapping):
            raise ProjectError("workflow provenance.dependencies must be an object")
        expected_dependencies = {
            task["task_id"]: task.get("depends_on", [])
            for task in tasks
        }
        manifest_dependencies = {
            task["id"]: task.get("depends_on", [])
            for task in manifest_tasks
        }
        if dict(dependencies) != expected_dependencies or expected_dependencies != manifest_dependencies:
            raise ProjectError("workflow dependency graph does not match its preserved input manifest")
        for task in tasks:
            _validate_workflow_task_record(task)
            manifest_task = manifest_task_index[task["task_id"]]
            if task.get("kind") != manifest_task.get("kind"):
                raise ProjectError(f"workflow task {task['task_id']!r} kind does not match its input")
            if task.get("kind") == "engine" and task.get("engine_id") != manifest_task.get("engine"):
                raise ProjectError(f"workflow task {task['task_id']!r} engine does not match its input")
            if task.get("kind") == "analysis" and task.get("operation") != manifest_task.get("operation"):
                raise ProjectError(f"workflow task {task['task_id']!r} operation does not match its input")

        succeeded = sum(task.get("status") == "succeeded" for task in tasks)
        failed = sum(task.get("status") == "failed" for task in tasks)
        skipped_tasks = sum(task.get("status") == "skipped" for task in tasks)
        artifact_skips = sum(
            len(task.get("skipped", []))
            for task in tasks
            if isinstance(task.get("skipped", []), list)
        )
        artifact_errors = sum(
            len(task.get("artifact_errors", []))
            for task in tasks
            if isinstance(task.get("artifact_errors", []), list)
        )
        expected_status = (
            "succeeded"
            if failed == 0 and skipped_tasks == 0 and artifact_skips == 0 and artifact_errors == 0
            else ("partial_failure" if succeeded else "failed")
        )
        execution = result_value.get("execution")
        if not isinstance(execution, Mapping):
            raise ProjectError("workflow result execution summary must be an object")
        expected_counts = {
            "task_count": len(tasks),
            "succeeded_tasks": succeeded,
            "failed_tasks": failed,
            "skipped_tasks": skipped_tasks,
            "artifact_skipped_count": artifact_skips,
            "artifact_error_count": artifact_errors,
        }
        for field, expected in expected_counts.items():
            if execution.get(field) != expected:
                raise ProjectError(f"workflow execution.{field} does not match its task records")
        if result_value.get("status") != expected_status:
            raise ProjectError("workflow overall status does not match its task/artifact outcomes")

        task_artifacts: dict[str, dict[str, dict[str, str]]] = {}
        artifacts_to_store: list[dict[str, Any]] = []
        artifact_refs: list[dict[str, str]] = []
        seen_hashes: set[str] = set()
        for task in tasks:
            task_id = task["task_id"]
            task_kind = task.get("kind")
            if task_kind not in {"engine", "analysis"}:
                raise ProjectError(f"workflow task {task_id!r} has an unsupported kind")
            if task.get("status") not in {"succeeded", "failed", "skipped"}:
                raise ProjectError(f"workflow task {task_id!r} has an unsupported status")
            if task_kind == "engine":
                engine_result = task.get("engine_result")
                engine_digest = task.get("engine_result_sha256")
                has_preserved_result = engine_result is not None or engine_digest is not None
                if task.get("status") == "succeeded" or has_preserved_result:
                    if not isinstance(engine_result, Mapping):
                        raise ProjectError(f"workflow engine task {task_id!r} has an invalid preserved result")
                    calculated_engine_hash = hashlib.sha256(
                        _canonical_json(engine_result).encode("utf-8")
                    ).hexdigest()
                    if calculated_engine_hash != engine_digest:
                        raise ProjectError(f"workflow engine task {task_id!r} result SHA-256 mismatch")
                    _verify_workflow_engine_provenance(
                        engine_result, manifest_task_index[task_id], task_id
                    )

            raw_artifacts = task.get("artifacts", [])
            if not isinstance(raw_artifacts, list):
                raise ProjectError(f"workflow task {task_id!r}.artifacts must be an array")
            task_artifacts[task_id] = {}
            for index, item in enumerate(raw_artifacts):
                if not isinstance(item, Mapping):
                    raise ProjectError(f"workflow task {task_id!r} artifact {index} is invalid")
                artifact = item.get("artifact")
                if not isinstance(artifact, Mapping):
                    raise ProjectError(f"workflow task {task_id!r} artifact {index} is missing its payload")
                digest = artifact_sha256(artifact)
                if digest != item.get("artifact_sha256"):
                    raise ProjectError(f"workflow task {task_id!r} artifact SHA-256 mismatch")
                artifact_id = artifact.get("artifact_id")
                artifact_type = artifact.get("artifact_type")
                if item.get("artifact_id") != artifact_id or item.get("artifact_type") != artifact_type:
                    raise ProjectError(f"workflow task {task_id!r} artifact identity metadata mismatch")
                artifacts_to_store.append(dict(artifact))
                task_artifacts[task_id][artifact_type] = {
                    "artifact_id": artifact_id,
                    "sha256": digest,
                }
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                producer = (
                    task.get("engine_id")
                    if task_kind == "engine"
                    else f"analysis:{task.get('operation', 'unknown')}"
                )
                if not isinstance(producer, str) or not producer.strip():
                    raise ProjectError(
                        f"workflow task {task_id!r} artifact producer identity is missing"
                    )
                artifact_refs.append({
                    "sha256": digest,
                    "artifact_id": artifact_id,
                    "artifact_type": artifact_type,
                    "task_id": task_id,
                    "producer": producer,
                })

        task_index = {task["task_id"]: task for task in tasks}
        for task in tasks:
            if task.get("kind") != "analysis" or task.get("status") != "succeeded":
                continue
            source = task.get("input")
            if not isinstance(source, Mapping):
                raise ProjectError(f"analysis task {task['task_id']!r} is missing its input reference")
            _verify_workflow_analysis_specification(
                task, manifest_task_index[task["task_id"]]
            )
            source_task_id = source.get("task_id")
            source_type = source.get("artifact_type")
            if source_task_id not in task_index or source_task_id not in task.get("depends_on", []):
                raise ProjectError(f"analysis task {task['task_id']!r} references an invalid producer task")
            if task_index[source_task_id].get("status") != "succeeded":
                raise ProjectError(f"analysis task {task['task_id']!r} consumed a non-successful producer")
            source_artifact = task_artifacts.get(source_task_id, {}).get(source_type)
            if not isinstance(source_artifact, Mapping):
                raise ProjectError(f"analysis task {task['task_id']!r} input artifact is absent from its producer")
            if (
                source.get("artifact_id") != source_artifact["artifact_id"]
                or source.get("artifact_sha256") != source_artifact["sha256"]
            ):
                raise ProjectError(f"analysis task {task['task_id']!r} input artifact reference mismatch")
            parent_entry = next(
                (
                    item for item in task_index[source_task_id].get("artifacts", [])
                    if isinstance(item, Mapping)
                    and item.get("artifact_id") == source_artifact["artifact_id"]
                    and item.get("artifact_type") == source_type
                ),
                None,
            )
            if not isinstance(parent_entry, Mapping) or not isinstance(parent_entry.get("artifact"), Mapping):
                raise ProjectError(f"analysis task {task['task_id']!r} producer artifact payload is missing")
            _verify_workflow_analysis_artifact_lineage(task, parent_entry["artifact"])

        result_sha256 = hashlib.sha256(result_bytes).hexdigest()
        # Commit the workflow result first; if artifact storage then fails,
        # verify() will identify the unindexed workflow record for recovery.
        _atomic_write(result_path, result_bytes)
        for artifact in artifacts_to_store:
            self.store.put(artifact)

        new_entry = {
            "workflow_id": workflow_id,
            "title": title.strip(),
            "status": expected_status,
            "result_path": result_relative,
            "result_sha256": result_sha256,
            "input_sha256": input_sha256,
            "task_count": len(tasks),
            "succeeded_tasks": succeeded,
            "failed_tasks": failed,
            "skipped_tasks": skipped_tasks,
            "artifact_skipped_count": artifact_skips,
            "artifact_error_count": artifact_errors,
            "artifact_refs": artifact_refs,
            "added_at_utc": _utc_now(),
        }
        data["workflows"].append(new_entry)
        data["workflows"].sort(key=lambda item: item["workflow_id"])
        data["layout"] = {
            "experiments_directory": "experiments",
            "artifact_store_directory": "artifacts",
            "workflows_directory": "workflows",
        }
        data["project"]["updated_at_utc"] = _utc_now()
        self._write_manifest(data)
        return {
            "status": "added",
            "project_id": data["project"]["id"],
            "workflow_id": workflow_id,
            "workflow_status": expected_status,
            "result_sha256": result_sha256,
            "task_count": len(tasks),
            "artifact_count": len(artifact_refs),
            "skipped_count": skipped_tasks + artifact_skips,
            "error_count": failed + artifact_errors,
        }

    def list_workflows(self) -> list[dict[str, Any]]:
        """Return saved dependency-aware workflow records without loading outputs."""
        manifest = _validate_project_manifest(self._read_manifest())
        return [dict(item) for item in manifest["workflows"]]

    def describe(self) -> dict[str, Any]:
        """Return the project identity and experiment count without loading results."""
        manifest = self._read_manifest()
        return {
            "schema": PROJECT_SCHEMA,
            "schema_version": PROJECT_SCHEMA_VERSION,
            "project": dict(manifest["project"]),
            "experiment_count": len(manifest["experiments"]),
            "workflow_count": len(manifest["workflows"]),
            "root": str(self.root),
        }

    def list_experiments(self) -> list[dict[str, Any]]:
        """Return project experiment entries without loading results or artifacts."""
        manifest = self._read_manifest()
        return [dict(item) for item in manifest["experiments"]]

    def verify(self) -> dict[str, Any]:
        """Verify project files, report-to-result links, artifact references and store."""
        with _project_guard(self.root):
            return self._verify_unlocked()

    def _verify_unlocked(self) -> dict[str, Any]:
        manifest = self._read_manifest()
        issues: list[dict[str, Any]] = []
        verified_experiments = 0
        verified_workflows = 0
        verified_artifacts: set[str] = set()
        indexed_paths: set[str] = {self.manifest_name}
        for entry in manifest["experiments"]:
            experiment_id = entry["experiment_id"]
            indexed_paths.add(entry["result_path"])
            indexed_paths.add(entry["ingestion_report_path"])
            try:
                result_path = self._safe_path(entry["result_path"])
                raw_result = result_path.read_bytes()
                result_value = json.loads(raw_result.decode("utf-8"))
                result_canonical = _canonical_json(result_value).encode("utf-8")
                if raw_result != result_canonical:
                    raise ProjectError("experiment result is not stored as canonical JSON")
                actual_result_hash = hashlib.sha256(result_canonical).hexdigest()
                if actual_result_hash != entry["result_sha256"]:
                    raise ProjectError("experiment result SHA-256 does not match the project index")
                if not isinstance(result_value, Mapping):
                    raise ProjectError("experiment result must be a JSON object")
                result_experiment = result_value.get("experiment")
                result_provenance = result_value.get("provenance")
                if not isinstance(result_experiment, Mapping) or result_experiment.get("id") != experiment_id:
                    raise ProjectError("experiment result ID does not match the project index")
                if not isinstance(result_provenance, Mapping) or result_provenance.get("input_sha256") != entry["input_sha256"]:
                    raise ProjectError("experiment input SHA-256 does not match the project index")

                report_path = self._safe_path(entry["ingestion_report_path"])
                raw_report = report_path.read_bytes()
                report_value = json.loads(raw_report.decode("utf-8"))
                report_canonical = _canonical_json(report_value).encode("utf-8")
                if raw_report != report_canonical:
                    raise ProjectError("ingestion report is not stored as canonical JSON")
                actual_report_hash = hashlib.sha256(report_canonical).hexdigest()
                if actual_report_hash != entry["ingestion_report_sha256"]:
                    raise ProjectError("ingestion report SHA-256 does not match the project index")
                if not isinstance(report_value, Mapping):
                    raise ProjectError("experiment ingestion report must be a JSON object")
                if report_value.get("schema") != "qalc.experiment-artifact-ingestion" or report_value.get("schema_version") != 1:
                    raise ProjectError("experiment ingestion report schema is unsupported")
                if report_value.get("experiment") != result_experiment:
                    raise ProjectError("ingestion report experiment metadata does not match its source result")
                if report_value.get("status") != entry["status"]:
                    raise ProjectError("project status does not match the ingestion report")
                if report_value.get("source_experiment_sha256") != entry["result_sha256"]:
                    raise ProjectError("ingestion report does not reference the preserved experiment result")
                if report_value.get("source_input_sha256") != entry["input_sha256"]:
                    raise ProjectError("ingestion report input hash does not match the project index")
                summary = report_value.get("summary")
                if not isinstance(summary, Mapping):
                    raise ProjectError("ingestion report summary must be an object")
                for field in ("task_count", "artifact_count", "skipped_count", "error_count"):
                    if summary.get(field) != entry[field]:
                        raise ProjectError(f"project {field} does not match the ingestion report")

                artifact_items = report_value.get("artifacts")
                if not isinstance(artifact_items, list):
                    raise ProjectError("ingestion report artifacts must be an array")
                report_refs = []
                for item in artifact_items:
                    if not isinstance(item, Mapping):
                        raise ProjectError("ingestion report contains an invalid artifact reference")
                    required_reference_fields = ("sha256", "artifact_id", "artifact_type", "task_id", "engine_id")
                    if any(not isinstance(item.get(field), str) for field in required_reference_fields):
                        raise ProjectError("ingestion report contains an incomplete artifact reference")
                    report_refs.append({
                        field: item[field]
                        for field in required_reference_fields
                    })
                if report_refs != entry["artifact_refs"]:
                    raise ProjectError("project artifact references do not match the ingestion report")
                for ref in report_refs:
                    self.store.get(ref["sha256"])
                    verified_artifacts.add(ref["sha256"])
                verified_experiments += 1
            except (OSError, UnicodeError, json.JSONDecodeError, ProjectError, ArtifactStoreError, KeyError, TypeError, AttributeError) as exc:
                issues.append({
                    "kind": "invalid_experiment",
                    "experiment_id": experiment_id,
                    "reason": str(exc),
                })

        for entry in manifest["workflows"]:
            workflow_id = entry["workflow_id"]
            indexed_paths.add(entry["result_path"])
            try:
                result_path = self._safe_path(entry["result_path"])
                raw_result = result_path.read_bytes()
                result_value = json.loads(raw_result.decode("utf-8"))
                result_canonical = _canonical_json(result_value).encode("utf-8")
                if raw_result != result_canonical:
                    raise ProjectError("workflow result is not stored as canonical JSON")
                actual_result_hash = hashlib.sha256(result_canonical).hexdigest()
                if actual_result_hash != entry["result_sha256"]:
                    raise ProjectError("workflow result SHA-256 does not match the project index")
                if not isinstance(result_value, Mapping):
                    raise ProjectError("workflow result must be a JSON object")
                if result_value.get("schema") != "qalc.workflow-run-result" or result_value.get("schema_version") != 1:
                    raise ProjectError("workflow result schema is unsupported")
                result_workflow = result_value.get("workflow")
                if not isinstance(result_workflow, Mapping) or result_workflow.get("id") != workflow_id:
                    raise ProjectError("workflow result ID does not match the project index")
                if result_workflow.get("title") != entry["title"]:
                    raise ProjectError("workflow title does not match the project index")

                provenance = result_value.get("provenance")
                if not isinstance(provenance, Mapping):
                    raise ProjectError("workflow result provenance must be an object")
                if provenance.get("input_sha256") != entry["input_sha256"]:
                    raise ProjectError("workflow input SHA-256 does not match the project index")
                input_manifest = provenance.get("input_manifest")
                if not isinstance(input_manifest, Mapping):
                    raise ProjectError("workflow input manifest is missing")
                actual_input_hash = hashlib.sha256(
                    _canonical_json(input_manifest).encode("utf-8")
                ).hexdigest()
                if actual_input_hash != entry["input_sha256"]:
                    raise ProjectError("workflow input manifest fingerprint mismatch")
                if input_manifest.get("workflow") != result_workflow:
                    raise ProjectError("workflow metadata does not match its preserved input")

                tasks = result_value.get("tasks")
                if not isinstance(tasks, list) or not tasks:
                    raise ProjectError("workflow result tasks must be a non-empty array")
                task_ids = [
                    task.get("task_id") if isinstance(task, Mapping) else None
                    for task in tasks
                ]
                if not all(isinstance(task_id, str) and task_id for task_id in task_ids):
                    raise ProjectError("workflow result contains a task without a valid ID")
                if len(set(task_ids)) != len(task_ids):
                    raise ProjectError("workflow result contains duplicate task IDs")
                if provenance.get("task_order") != task_ids:
                    raise ProjectError("workflow task order does not match its result records")
                manifest_tasks = input_manifest.get("tasks")
                if not isinstance(manifest_tasks, list):
                    raise ProjectError("workflow input manifest tasks must be an array")
                manifest_ids = [
                    task.get("id") if isinstance(task, Mapping) else None
                    for task in manifest_tasks
                ]
                if manifest_ids != task_ids:
                    raise ProjectError("workflow result task IDs do not match its preserved input")
                expected_dependencies = {
                    task["task_id"]: task.get("depends_on", [])
                    for task in tasks
                }
                manifest_dependencies = {
                    task["id"]: task.get("depends_on", [])
                    for task in manifest_tasks if isinstance(task, Mapping)
                }
                if (
                    provenance.get("dependencies") != expected_dependencies
                    or expected_dependencies != manifest_dependencies
                ):
                    raise ProjectError("workflow dependency graph does not match its preserved input")
                manifest_task_index = {
                    task["id"]: task for task in manifest_tasks if isinstance(task, Mapping)
                }
                for task in tasks:
                    manifest_task = manifest_task_index[task["task_id"]]
                    if task.get("kind") != manifest_task.get("kind"):
                        raise ProjectError(f"workflow task {task['task_id']!r} kind does not match its input")
                    if task.get("kind") == "engine" and task.get("engine_id") != manifest_task.get("engine"):
                        raise ProjectError(f"workflow task {task['task_id']!r} engine does not match its input")
                    if task.get("kind") == "analysis" and task.get("status") == "succeeded":
                        _verify_workflow_analysis_specification(task, manifest_task)

                succeeded = sum(task.get("status") == "succeeded" for task in tasks)
                failed = sum(task.get("status") == "failed" for task in tasks)
                skipped_tasks = sum(task.get("status") == "skipped" for task in tasks)
                artifact_skips = sum(
                    len(task.get("skipped", []))
                    for task in tasks
                    if isinstance(task.get("skipped", []), list)
                )
                artifact_errors = sum(
                    len(task.get("artifact_errors", []))
                    for task in tasks
                    if isinstance(task.get("artifact_errors", []), list)
                )
                expected_status = (
                    "succeeded"
                    if failed == 0 and skipped_tasks == 0 and artifact_skips == 0 and artifact_errors == 0
                    else ("partial_failure" if succeeded else "failed")
                )
                execution = result_value.get("execution")
                if not isinstance(execution, Mapping):
                    raise ProjectError("workflow execution summary must be an object")
                expected_counts = {
                    "task_count": len(tasks),
                    "succeeded_tasks": succeeded,
                    "failed_tasks": failed,
                    "skipped_tasks": skipped_tasks,
                    "artifact_skipped_count": artifact_skips,
                    "artifact_error_count": artifact_errors,
                }
                for field, expected in expected_counts.items():
                    if execution.get(field) != expected or entry.get(field) != expected:
                        raise ProjectError(f"workflow {field} does not match its preserved task records")
                if result_value.get("status") != expected_status or entry.get("status") != expected_status:
                    raise ProjectError("workflow overall status does not match its task/artifact outcomes")

                task_index = {task["task_id"]: task for task in tasks}
                task_artifacts: dict[str, dict[str, dict[str, str]]] = {}
                result_refs: list[dict[str, str]] = []
                seen_hashes: set[str] = set()
                for task in tasks:
                    _validate_workflow_task_record(task)
                    task_id = task["task_id"]
                    task_artifacts[task_id] = {}
                    if task.get("kind") == "engine":
                        engine_result = task.get("engine_result")
                        engine_digest = task.get("engine_result_sha256")
                        has_preserved_result = engine_result is not None or engine_digest is not None
                        if task.get("status") == "succeeded" or has_preserved_result:
                            if not isinstance(engine_result, Mapping):
                                raise ProjectError(f"workflow task {task_id!r} has an invalid preserved engine result")
                            engine_hash = hashlib.sha256(
                                _canonical_json(engine_result).encode("utf-8")
                            ).hexdigest()
                            if engine_hash != engine_digest:
                                raise ProjectError(f"workflow task {task_id!r} engine-result hash mismatch")
                            _verify_workflow_engine_provenance(
                                engine_result, manifest_task_index[task_id], task_id
                            )

                    artifacts = task.get("artifacts", [])
                    if not isinstance(artifacts, list):
                        raise ProjectError(f"workflow task {task_id!r}.artifacts must be an array")
                    for artifact_entry in artifacts:
                        if not isinstance(artifact_entry, Mapping):
                            raise ProjectError(f"workflow task {task_id!r} contains an invalid artifact entry")
                        artifact = artifact_entry.get("artifact")
                        if not isinstance(artifact, Mapping):
                            raise ProjectError(f"workflow task {task_id!r} artifact payload is missing")
                        digest = artifact_sha256(artifact)
                        if digest != artifact_entry.get("artifact_sha256"):
                            raise ProjectError(f"workflow task {task_id!r} artifact hash mismatch")
                        artifact_id = artifact.get("artifact_id")
                        artifact_type = artifact.get("artifact_type")
                        if (
                            artifact_id != artifact_entry.get("artifact_id")
                            or artifact_type != artifact_entry.get("artifact_type")
                        ):
                            raise ProjectError(f"workflow task {task_id!r} artifact identity mismatch")
                        stored_artifact = self.store.get(digest)
                        if stored_artifact != dict(artifact):
                            raise ProjectError(f"workflow task {task_id!r} artifact differs from the project store")
                        task_artifacts[task_id][artifact_type] = {
                            "artifact_id": artifact_id,
                            "sha256": digest,
                        }
                        verified_artifacts.add(digest)
                        if digest in seen_hashes:
                            continue
                        seen_hashes.add(digest)
                        producer = (
                            task.get("engine_id")
                            if task.get("kind") == "engine"
                            else f"analysis:{task.get('operation', 'unknown')}"
                        )
                        result_refs.append({
                            "sha256": digest,
                            "artifact_id": artifact_id,
                            "artifact_type": artifact_type,
                            "task_id": task_id,
                            "producer": producer,
                        })

                for task in tasks:
                    if task.get("kind") != "analysis" or task.get("status") != "succeeded":
                        continue
                    source = task.get("input")
                    if not isinstance(source, Mapping):
                        raise ProjectError(f"analysis task {task['task_id']!r} input reference is missing")
                    source_task_id = source.get("task_id")
                    source_type = source.get("artifact_type")
                    if (
                        source_task_id not in task_index
                        or source_task_id not in task.get("depends_on", [])
                        or task_index[source_task_id].get("status") != "succeeded"
                    ):
                        raise ProjectError(f"analysis task {task['task_id']!r} has an invalid producer dependency")
                    source_artifact = task_artifacts.get(source_task_id, {}).get(source_type)
                    if not isinstance(source_artifact, Mapping):
                        raise ProjectError(f"analysis task {task['task_id']!r} producer artifact is missing")
                    if (
                        source.get("artifact_id") != source_artifact["artifact_id"]
                        or source.get("artifact_sha256") != source_artifact["sha256"]
                    ):
                        raise ProjectError(f"analysis task {task['task_id']!r} producer artifact reference mismatch")
                    parent_entry = next(
                        (
                            item for item in task_index[source_task_id].get("artifacts", [])
                            if isinstance(item, Mapping)
                            and item.get("artifact_id") == source_artifact["artifact_id"]
                            and item.get("artifact_type") == source_type
                        ),
                        None,
                    )
                    if not isinstance(parent_entry, Mapping) or not isinstance(parent_entry.get("artifact"), Mapping):
                        raise ProjectError(f"analysis task {task['task_id']!r} producer artifact payload is missing")
                    _verify_workflow_analysis_artifact_lineage(task, parent_entry["artifact"])

                if result_refs != entry["artifact_refs"]:
                    raise ProjectError("workflow artifact references do not match the preserved result")
                verified_workflows += 1
            except (
                OSError, UnicodeError, json.JSONDecodeError, ProjectError,
                ArtifactStoreError, KeyError, TypeError, AttributeError, ValueError,
            ) as exc:
                issues.append({
                    "kind": "invalid_workflow",
                    "workflow_id": workflow_id,
                    "reason": str(exc),
                })

        store_report = self.store.verify()
        for issue in store_report.get("issues", []):
            issues.append({"kind": "artifact_store_issue", **issue})

        # Report unexpected files without traversing symlinked directories.
        for top_name in ("experiments", "workflows"):
            top = self.root / top_name
            if top.is_symlink():
                issues.append({
                    "kind": "unsafe_project_path",
                    "path": top_name,
                    "reason": "project directory must not be a symlink",
                })
                continue
            if top.exists() and top.is_dir():
                for path in top.rglob("*"):
                    relative = path.relative_to(self.root).as_posix()
                    if path.is_symlink():
                        issues.append({
                            "kind": "unsafe_project_path",
                            "path": relative,
                            "reason": "project entries must not be symlinks",
                        })
                    elif path.is_file() and relative not in indexed_paths:
                        issues.append({
                            "kind": "unindexed_project_file",
                            "path": relative,
                        })

        invalid = any(issue["kind"] in {"invalid_experiment", "invalid_workflow", "unsafe_project_path"} for issue in issues)
        status = "corrupt" if invalid or store_report["status"] == "corrupt" else (
            "attention_required" if issues or store_report["status"] == "attention_required" else "valid"
        )
        return {
            "status": status,
            "project_id": manifest["project"]["id"],
            "experiment_count": len(manifest["experiments"]),
            "verified_experiment_count": verified_experiments,
            "workflow_count": len(manifest["workflows"]),
            "verified_workflow_count": verified_workflows,
            "artifact_reference_count": len(verified_artifacts),
            "artifact_store": store_report,
            "issues": issues,
        }


__all__ = [
    "PROJECT_SCHEMA",
    "PROJECT_SCHEMA_VERSION",
    "ProjectError",
    "ProjectWorkspace",
]
