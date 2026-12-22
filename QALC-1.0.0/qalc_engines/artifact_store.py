"""Local content-addressed storage for validated QALC scientific artifacts.

The v1 store is intentionally single-writer and local. Each artifact is stored
as canonical strict JSON under its SHA-256, with a small metadata manifest.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from threading import RLock
from typing import Any

from .locking import InterprocessLockError, interprocess_file_lock

from .artifacts import (
    ARTIFACT_TYPES,
    artifact_sha256,
    validate_artifact,
)

STORE_SCHEMA = "qalc.artifact-store"
STORE_SCHEMA_VERSION = 1
_HASH = re.compile(r"^[0-9a-f]{64}$")
_STORE_ID = re.compile(r"^[0-9a-f]{32}$")
_WRITE_LOCK = RLock()


class ArtifactStoreError(ValueError):
    """Raised for invalid stores, missing objects, or integrity failures."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ArtifactStoreError(f"value is not strict JSON: {exc}") from exc


def _require_utc_timestamp(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ArtifactStoreError(f"{label} must be a non-empty UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ArtifactStoreError(f"{label} must be an ISO 8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ArtifactStoreError(f"{label} must use UTC")
    return value


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ArtifactStoreError(f"refusing to replace symlink: {path.name}")
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=".qalc-tmp-", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as temporary:
            temporary_name = temporary.name
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, path)
    except OSError as exc:
        raise ArtifactStoreError(f"could not atomically write {path.name}: {exc}") from exc
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


class ArtifactStore:
    """A local, content-addressed store of validated scientific artifact JSON.

    The store serializes writers across threads and cooperating local processes.
    Advisory file locks are intended for local filesystems, not network stores.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser()
        self.manifest_path = self.root / "store.json"
        self.objects_path = self.root / "objects"

    def _ensure_layout(self) -> None:
        if self.root.is_symlink():
            raise ArtifactStoreError("artifact store root must not be a symlink")
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ArtifactStoreError(f"could not create artifact store: {exc}") from exc
        if not self.root.is_dir():
            raise ArtifactStoreError("artifact store root is not a directory")
        if self.objects_path.is_symlink():
            raise ArtifactStoreError("artifact store objects directory must not be a symlink")
        try:
            self.objects_path.mkdir(exist_ok=True)
        except OSError as exc:
            raise ArtifactStoreError(f"could not create artifact objects directory: {exc}") from exc

    def _new_manifest(self) -> dict[str, Any]:
        now = _utc_now()
        return {
            "schema": STORE_SCHEMA,
            "schema_version": STORE_SCHEMA_VERSION,
            "store_id": os.urandom(16).hex(),
            "created_at_utc": now,
            "updated_at_utc": now,
            "objects": [],
        }

    def _read_manifest(self) -> dict[str, Any] | None:
        if self.root.is_symlink():
            raise ArtifactStoreError("artifact store root must not be a symlink")
        if self.root.exists() and not self.root.is_dir():
            raise ArtifactStoreError("artifact store root is not a directory")
        if self.manifest_path.is_symlink():
            raise ArtifactStoreError("artifact store manifest must not be a symlink")
        if not self.manifest_path.exists():
            return None
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ArtifactStoreError(f"could not read artifact store manifest: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ArtifactStoreError("artifact store manifest must be a JSON object")
        allowed = {
            "schema", "schema_version", "store_id",
            "created_at_utc", "updated_at_utc", "objects",
        }
        if set(manifest) != allowed:
            raise ArtifactStoreError("artifact store manifest has missing or unsupported fields")
        if manifest.get("schema") != STORE_SCHEMA:
            raise ArtifactStoreError(f"manifest schema must be {STORE_SCHEMA!r}")
        if manifest.get("schema_version") != STORE_SCHEMA_VERSION:
            raise ArtifactStoreError(f"manifest schema_version must be {STORE_SCHEMA_VERSION}")
        store_id = manifest.get("store_id")
        if not isinstance(store_id, str) or not _STORE_ID.fullmatch(store_id):
            raise ArtifactStoreError("manifest store_id is invalid")
        _require_utc_timestamp(manifest.get("created_at_utc"), "manifest.created_at_utc")
        _require_utc_timestamp(manifest.get("updated_at_utc"), "manifest.updated_at_utc")
        objects = manifest.get("objects")
        if not isinstance(objects, list):
            raise ArtifactStoreError("manifest.objects must be an array")
        seen: set[str] = set()
        for index, entry_value in enumerate(objects):
            if not isinstance(entry_value, dict):
                raise ArtifactStoreError(f"manifest.objects[{index}] must be an object")
            if set(entry_value) != {
                "sha256", "artifact_id", "artifact_type",
                "producer_engine_id", "created_at_utc",
            }:
                raise ArtifactStoreError(
                    f"manifest.objects[{index}] has missing or unsupported fields"
                )
            digest = entry_value.get("sha256")
            if not isinstance(digest, str) or not _HASH.fullmatch(digest):
                raise ArtifactStoreError(f"manifest.objects[{index}].sha256 is invalid")
            if digest in seen:
                raise ArtifactStoreError(f"manifest contains duplicate object hash {digest}")
            seen.add(digest)
            for field in ("artifact_id", "artifact_type", "producer_engine_id"):
                field_value = entry_value.get(field)
                if not isinstance(field_value, str) or not field_value.strip():
                    raise ArtifactStoreError(f"manifest.objects[{index}].{field} is invalid")
            if entry_value["artifact_type"] not in ARTIFACT_TYPES:
                raise ArtifactStoreError(
                    f"manifest.objects[{index}].artifact_type is unsupported"
                )
            _require_utc_timestamp(
                entry_value.get("created_at_utc"),
                f"manifest.objects[{index}].created_at_utc",
            )
        return manifest

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        _atomic_write(
            self.manifest_path,
            _canonical_json(manifest).encode("utf-8"),
        )

    def _object_path(self, digest: str) -> Path:
        if not isinstance(digest, str) or not _HASH.fullmatch(digest):
            raise ArtifactStoreError("artifact SHA-256 must be 64 lowercase hexadecimal characters")
        return self.objects_path / f"{digest}.json"

    def put(self, artifact: dict[str, Any]) -> dict[str, Any]:
        """Validate and store one artifact, deduplicating by its full-record hash."""
        normalized = validate_artifact(artifact)
        digest = artifact_sha256(normalized)
        object_bytes = _canonical_json(normalized).encode("utf-8")
        object_path = self._object_path(digest)

        with _WRITE_LOCK:
            self._ensure_layout()
            try:
                with interprocess_file_lock(self.root / ".qalc-store.lock"):
                    self._ensure_layout()
                    manifest = self._read_manifest() or self._new_manifest()
                    existing = next(
                        (entry for entry in manifest["objects"] if entry["sha256"] == digest),
                        None,
                    )
                    created = not object_path.exists()
                    if object_path.is_symlink():
                        raise ArtifactStoreError("artifact object path must not be a symlink")
                    if created:
                        _atomic_write(object_path, object_bytes)
                    else:
                        stored = self._read_and_validate_object(object_path, digest)
                        if stored != normalized:
                            raise ArtifactStoreError(
                                "existing content-addressed object does not match the supplied artifact"
                            )

                    if existing is None:
                        producer = normalized["producer"]
                        manifest["objects"].append({
                            "sha256": digest,
                            "artifact_id": normalized["artifact_id"],
                            "artifact_type": normalized["artifact_type"],
                            "producer_engine_id": producer["engine_id"],
                            "created_at_utc": normalized["created_at_utc"],
                        })
                        manifest["objects"].sort(key=lambda entry: entry["sha256"])
                    elif (
                        existing["artifact_id"] != normalized["artifact_id"]
                        or existing["artifact_type"] != normalized["artifact_type"]
                        or existing["producer_engine_id"] != normalized["producer"]["engine_id"]
                    ):
                        raise ArtifactStoreError(
                            "manifest metadata conflicts with the content-addressed artifact"
                        )
                    manifest["updated_at_utc"] = _utc_now()
                    self._write_manifest(manifest)
            except InterprocessLockError as exc:
                raise ArtifactStoreError(str(exc)) from exc

        return {
            "sha256": digest,
            "artifact_id": normalized["artifact_id"],
            "artifact_type": normalized["artifact_type"],
            "created": created,
            "deduplicated": not created,
        }

    def _read_and_validate_object(self, path: Path, expected_digest: str) -> dict[str, Any]:
        if path.is_symlink():
            raise ArtifactStoreError("artifact object path must not be a symlink")
        try:
            raw = path.read_bytes()
            value = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ArtifactStoreError(
                f"could not read artifact object {expected_digest}: {exc}"
            ) from exc
        try:
            normalized = validate_artifact(value)
            canonical_bytes = _canonical_json(normalized).encode("utf-8")
            actual_digest = artifact_sha256(normalized)
        except (TypeError, ValueError) as exc:
            raise ArtifactStoreError(
                f"artifact object {expected_digest} failed validation: {exc}"
            ) from exc
        if raw != canonical_bytes:
            raise ArtifactStoreError(
                f"artifact object {expected_digest} is not stored as canonical JSON"
            )
        if actual_digest != expected_digest:
            raise ArtifactStoreError(
                f"artifact object hash mismatch: expected {expected_digest}, got {actual_digest}"
            )
        return normalized

    def get(self, digest: str) -> dict[str, Any]:
        """Load one indexed artifact and revalidate its contents and fingerprint."""
        object_path = self._object_path(digest)
        manifest = self._read_manifest()
        if manifest is None:
            raise ArtifactStoreError("artifact store has not been initialized")
        entry = next(
            (item for item in manifest["objects"] if item["sha256"] == digest),
            None,
        )
        if entry is None:
            raise ArtifactStoreError(f"artifact {digest} is not indexed in this store")
        if self.objects_path.is_symlink():
            raise ArtifactStoreError("artifact store objects directory must not be a symlink")
        artifact = self._read_and_validate_object(object_path, digest)
        actual_metadata = {
            "artifact_id": artifact["artifact_id"],
            "artifact_type": artifact["artifact_type"],
            "producer_engine_id": artifact["producer"]["engine_id"],
            "created_at_utc": artifact["created_at_utc"],
        }
        expected_metadata = {
            key: entry[key] for key in actual_metadata
        }
        if actual_metadata != expected_metadata:
            raise ArtifactStoreError(
                f"artifact {digest} does not match its indexed manifest metadata"
            )
        return artifact

    def list(self) -> list[dict[str, Any]]:
        """Return indexed artifact metadata without loading payload arrays."""
        manifest = self._read_manifest()
        if self.objects_path.is_symlink():
            raise ArtifactStoreError("artifact store objects directory must not be a symlink")
        if manifest is None:
            return []
        return [dict(entry) for entry in manifest["objects"]]

    def verify(self) -> dict[str, Any]:
        """Verify a consistent store snapshot while excluding cooperating writers."""
        if self.root.is_symlink() or not self.root.exists():
            return self._verify_unlocked()
        with _WRITE_LOCK:
            try:
                with interprocess_file_lock(self.root / ".qalc-store.lock"):
                    return self._verify_unlocked()
            except InterprocessLockError as exc:
                raise ArtifactStoreError(str(exc)) from exc

    def _verify_unlocked(self) -> dict[str, Any]:
        """Verify every indexed artifact; report unindexed files as orphans."""
        manifest = self._read_manifest()
        if self.objects_path.is_symlink():
            return {
                "status": "corrupt",
                "object_count": 0 if manifest is None else len(manifest["objects"]),
                "verified_count": 0,
                "issues": [{
                    "kind": "invalid_store",
                    "reason": "artifact store objects directory must not be a symlink",
                }],
            }
        if manifest is None:
            return {
                "status": "empty",
                "object_count": 0,
                "verified_count": 0,
                "issues": [],
            }
        issues: list[dict[str, Any]] = []
        verified = 0
        indexed = {entry["sha256"] for entry in manifest["objects"]}
        for digest in sorted(indexed):
            try:
                self.get(digest)
                verified += 1
            except ArtifactStoreError as exc:
                issues.append({
                    "kind": "invalid_object",
                    "sha256": digest,
                    "reason": str(exc),
                })
        if self.objects_path.exists():
            if not self.objects_path.is_dir():
                issues.append({
                    "kind": "invalid_store",
                    "reason": "artifact store objects path is not a directory",
                })
            else:
                for path in sorted(self.objects_path.iterdir()):
                    if path.is_symlink():
                        issues.append({
                            "kind": "unsafe_object_entry",
                            "file": path.name,
                            "reason": "object-store entries must not be symlinks",
                        })
                        continue
                    if path.is_file() and path.suffix == ".json":
                        digest = path.stem
                        if digest not in indexed:
                            issues.append({
                                "kind": "orphan_object",
                                "sha256": digest if _HASH.fullmatch(digest) else None,
                                "file": path.name,
                            })
                    else:
                        issues.append({
                            "kind": "unexpected_object_entry",
                            "file": path.name,
                        })
        elif indexed:
            issues.append({
                "kind": "invalid_store",
                "reason": "indexed artifacts exist but the objects directory is missing",
            })
        invalid = any(
            issue["kind"] in {"invalid_object", "invalid_store", "unsafe_object_entry"}
            for issue in issues
        )
        return {
            "status": "corrupt" if invalid else ("attention_required" if issues else "valid"),
            "object_count": len(indexed),
            "verified_count": verified,
            "issues": issues,
        }


__all__ = [
    "ArtifactStore",
    "ArtifactStoreError",
    "STORE_SCHEMA",
    "STORE_SCHEMA_VERSION",
]
