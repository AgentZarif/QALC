"""Portable local research-project workspace for QALC experiments and artifacts."""

from __future__ import annotations

from collections.abc import Mapping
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
from .ingestion import ingest_experiment_artifacts

PROJECT_SCHEMA = "qalc.research-project"
PROJECT_SCHEMA_VERSION = 1
_PROJECT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PROJECT_LOCK = RLock()


class ProjectError(ValueError):
    """Raised for invalid project manifests or unsafe workspace operations."""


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
        if entry.get("status") not in {"ingested", "partial", "no_artifacts", "failed"}:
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
        "skipped_tasks", "artifact_skip_count", "artifact_error_count",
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
        if entry.get("status") not in {"succeeded", "partial_failure", "failed"}:
            raise ProjectError(f"project.workflows[{index}].status is unsupported")
        expected_path = f"workflows/{workflow_id}/result.json"
        if entry.get("result_path") != expected_path:
            raise ProjectError(f"project.workflows[{index}].result_path is not canonical")
        _digest(entry.get("result_sha256"), f"project.workflows[{index}].result_sha256")
        _digest(entry.get("input_sha256"), f"project.workflows[{index}].input_sha256")
        for field in (
            "task_count", "succeeded_tasks", "failed_tasks", "skipped_tasks",
            "artifact_skip_count", "artifact_error_count",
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

    The workspace v1 manifest is local and single-writer across processes.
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
        with _PROJECT_LOCK:
            return cls._create_unlocked(
                root,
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
        with _PROJECT_LOCK:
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

    def describe(self) -> dict[str, Any]:
        """Return the project identity and experiment count without loading results."""
        manifest = self._read_manifest()
        return {
            "schema": PROJECT_SCHEMA,
            "schema_version": PROJECT_SCHEMA_VERSION,
            "project": dict(manifest["project"]),
            "experiment_count": len(manifest["experiments"]),
            "root": str(self.root),
        }

    def list_experiments(self) -> list[dict[str, Any]]:
        """Return project experiment entries without loading results or artifacts."""
        manifest = self._read_manifest()
        return [dict(item) for item in manifest["experiments"]]

    def verify(self) -> dict[str, Any]:
        """Verify project files, report-to-result links, artifact references and store."""
        with _PROJECT_LOCK:
            return self._verify_unlocked()

    def _verify_unlocked(self) -> dict[str, Any]:
        manifest = self._read_manifest()
        issues: list[dict[str, Any]] = []
        verified_experiments = 0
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

        store_report = self.store.verify()
        for issue in store_report.get("issues", []):
            issues.append({"kind": "artifact_store_issue", **issue})

        # Report unexpected files without traversing symlinked directories.
        for top_name in ("experiments",):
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

        invalid = any(issue["kind"] in {"invalid_experiment", "unsafe_project_path"} for issue in issues)
        status = "corrupt" if invalid or store_report["status"] == "corrupt" else (
            "attention_required" if issues or store_report["status"] == "attention_required" else "valid"
        )
        return {
            "status": status,
            "project_id": manifest["project"]["id"],
            "experiment_count": len(manifest["experiments"]),
            "verified_experiment_count": verified_experiments,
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
