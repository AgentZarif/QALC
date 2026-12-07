"""Portable, checksummed QALC model bundles.

A .qalc bundle is a ZIP container holding a strict JSON manifest, one sparse
CSR Hamiltonian matrix, and an optional sparse overlap matrix. The format
preserves import metadata; it does not attempt to serialize external geometry
or basis objects that the source adapter did not provide.
"""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import zipfile

import numpy as np
from scipy import sparse

from qalc_hamiltonian import Hamiltonian, HamiltonianError
from qalc_integrations import ImportedHamiltonian


BUNDLE_FORMAT = "qalc-model-bundle"
BUNDLE_FORMAT_VERSION = 1
DEFAULT_MAX_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
_MAX_MANIFEST_BYTES = 1 * 1024 * 1024


class BundleError(ValueError):
    """Raised when a QALC bundle cannot be safely saved or loaded."""


def _strict_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise BundleError("bundle metadata must be finite JSON-compatible data") from exc


def _sparse_npz_bytes(matrix: sparse.spmatrix) -> bytes:
    buffer = BytesIO()
    sparse.save_npz(buffer, sparse.csr_matrix(matrix), compressed=True)
    return buffer.getvalue()


def _sha256(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def _load_sparse_npz_bytes(
    payload: bytes,
    *,
    max_uncompressed_bytes: int,
    label: str,
):
    """Reject malformed or oversized nested NPZ archives before NumPy loads arrays."""
    try:
        with zipfile.ZipFile(BytesIO(payload), mode="r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            expected = {"indices.npy", "indptr.npy", "format.npy", "shape.npy", "data.npy"}
            if len(names) != len(set(names)) or set(names) != expected:
                raise BundleError(f"{label} is not a canonical QALC CSR NPZ matrix")
            total_size = sum(info.file_size for info in infos)
            if total_size > max_uncompressed_bytes:
                raise BundleError(
                    f"{label} expands to {total_size} bytes, exceeding "
                    f"max_uncompressed_bytes={max_uncompressed_bytes}"
                )
        return sparse.load_npz(BytesIO(payload)).tocsr()
    except BundleError:
        raise
    except (OSError, zipfile.BadZipFile, ValueError, KeyError) as exc:
        raise BundleError(f"{label} is not a valid sparse NPZ matrix: {exc}") from exc


def save_model_bundle(
    imported: ImportedHamiltonian,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Save an imported Hamiltonian and provenance to a portable .qalc file.

    The bundle stores the assembled Hamiltonian (CSR) and optional overlap
    matrix. Import metadata is retained as supplied by the adapter. The source
    validation report is saved for audit; it is recomputed when the bundle is
    loaded rather than trusted as a substitute for validation.
    """
    if not isinstance(imported, ImportedHamiltonian):
        raise TypeError("imported must be an ImportedHamiltonian")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")

    target = Path(path)
    if target.exists() and not overwrite:
        raise BundleError(f"destination already exists: {target}")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        model = imported.hamiltonian
        validation = model.validate(require_hermitian=True)
        if not validation.valid:
            raise BundleError(
                "refusing to save an invalid Hamiltonian: " + "; ".join(validation.errors)
            )

        matrix_bytes = _sparse_npz_bytes(model.assemble(format="csr"))
        overlap_matrix = model.overlap
        overlap_bytes = None if overlap_matrix is None else _sparse_npz_bytes(overlap_matrix)

        manifest: dict[str, Any] = {
            "format": BUNDLE_FORMAT,
            "format_version": BUNDLE_FORMAT_VERSION,
            "model": {
                "name": str(model.name),
                "dimension": int(model.dimension),
                "matrix_format": "scipy-csr-npz",
                "matrix_file": "hamiltonian.npz",
                "overlap_file": None if overlap_bytes is None else "overlap.npz",
            },
            "metadata": dict(imported.metadata),
            "source_validation": validation.to_dict(),
            "integrity": {
                "hamiltonian_sha256": _sha256(matrix_bytes),
                "overlap_sha256": None if overlap_bytes is None else _sha256(overlap_bytes),
            },
        }
        manifest_bytes = _strict_json_bytes(manifest)
        archive_buffer = BytesIO()
        with zipfile.ZipFile(
            archive_buffer,
            mode="w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as archive:
            archive.writestr("manifest.json", manifest_bytes)
            archive.writestr("hamiltonian.npz", matrix_bytes)
            if overlap_bytes is not None:
                archive.writestr("overlap.npz", overlap_bytes)

        # Write beside the destination and replace atomically after the archive
        # has been fully constructed. Never leave a partially written bundle.
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{target.name}.",
                suffix=".tmp",
                dir=target.parent,
                delete=False,
            ) as handle:
                temporary_path = handle.name
                handle.write(archive_buffer.getvalue())
                handle.flush()
                os.fsync(handle.fileno())

            if target.exists() and not overwrite:
                raise BundleError(f"destination already exists: {target}")
            os.replace(temporary_path, target)
            temporary_path = None
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except OSError:
                    pass
        return target
    except BundleError:
        raise
    except (OSError, zipfile.BadZipFile, HamiltonianError, ValueError, TypeError) as exc:
        raise BundleError(f"could not save QALC bundle {target}: {exc}") from exc


def load_model_bundle(
    path: str | Path,
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    hermiticity_tolerance: float = 1.0e-10,
) -> ImportedHamiltonian:
    """Load and revalidate a checksummed QALC model bundle.

    Archive member names are fixed and checked. Duplicate entries, unexpected
    files, excessive uncompressed sizes, unsupported schema versions, checksum
    mismatches, and invalid Hermitian matrices are rejected.
    """
    if (
        isinstance(max_uncompressed_bytes, (bool, np.bool_))
        or not isinstance(max_uncompressed_bytes, (int, np.integer))
        or max_uncompressed_bytes < 1
    ):
        raise BundleError("max_uncompressed_bytes must be a positive integer")
    try:
        tolerance = float(hermiticity_tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BundleError("hermiticity_tolerance must be finite and non-negative") from exc
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise BundleError("hermiticity_tolerance must be finite and non-negative")

    source = Path(path)
    try:
        with zipfile.ZipFile(source, mode="r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise BundleError("bundle contains duplicate archive entries")
            if "manifest.json" not in names:
                raise BundleError("bundle is missing manifest.json")
            if "hamiltonian.npz" not in names:
                raise BundleError("bundle is missing hamiltonian.npz")
            allowed_names = {"manifest.json", "hamiltonian.npz", "overlap.npz"}
            unexpected = set(names) - allowed_names
            if unexpected:
                raise BundleError(
                    "bundle contains unexpected archive entries: "
                    + ", ".join(sorted(unexpected))
                )
            total_size = sum(info.file_size for info in infos)
            if total_size > int(max_uncompressed_bytes):
                raise BundleError(
                    f"bundle expands to {total_size} bytes, exceeding "
                    f"max_uncompressed_bytes={max_uncompressed_bytes}"
                )
            manifest_info = archive.getinfo("manifest.json")
            if manifest_info.file_size > _MAX_MANIFEST_BYTES:
                raise BundleError("bundle manifest exceeds the 1 MiB safety limit")

            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
            if not isinstance(manifest, dict):
                raise BundleError("bundle manifest root must be a JSON object")
            if manifest.get("format") != BUNDLE_FORMAT:
                raise BundleError("file is not a QALC model bundle")
            if manifest.get("format_version") != BUNDLE_FORMAT_VERSION:
                raise BundleError(
                    f"unsupported QALC bundle version: {manifest.get('format_version')!r}"
                )

            model_info = manifest.get("model")
            metadata = manifest.get("metadata")
            integrity = manifest.get("integrity")
            if not isinstance(model_info, dict) or not isinstance(metadata, dict) or not isinstance(integrity, dict):
                raise BundleError("bundle manifest is missing model, metadata, or integrity objects")
            if model_info.get("matrix_format") != "scipy-csr-npz":
                raise BundleError("unsupported Hamiltonian matrix format")
            if model_info.get("matrix_file") != "hamiltonian.npz":
                raise BundleError("unsupported Hamiltonian matrix path")

            matrix_bytes = archive.read("hamiltonian.npz")
            if integrity.get("hamiltonian_sha256") != _sha256(matrix_bytes):
                raise BundleError("Hamiltonian matrix checksum mismatch")

            overlap_file = model_info.get("overlap_file")
            if overlap_file not in (None, "overlap.npz"):
                raise BundleError("unsupported overlap matrix path")
            overlap_bytes: bytes | None = None
            if overlap_file == "overlap.npz":
                if "overlap.npz" not in names:
                    raise BundleError("manifest declares an overlap matrix but file is missing")
                overlap_bytes = archive.read("overlap.npz")
                if integrity.get("overlap_sha256") != _sha256(overlap_bytes):
                    raise BundleError("overlap matrix checksum mismatch")
            elif "overlap.npz" in names or integrity.get("overlap_sha256") is not None:
                raise BundleError("bundle contains an undeclared overlap matrix")

        matrix = _load_sparse_npz_bytes(
            matrix_bytes,
            max_uncompressed_bytes=int(max_uncompressed_bytes),
            label="Hamiltonian matrix",
        )
        overlap = None
        if overlap_bytes is not None:
            overlap = _load_sparse_npz_bytes(
                overlap_bytes,
                max_uncompressed_bytes=int(max_uncompressed_bytes),
                label="overlap matrix",
            )

        dimension = model_info.get("dimension")
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 1
            or matrix.shape != (dimension, dimension)
        ):
            raise BundleError("matrix dimensions disagree with the bundle manifest")
        if overlap is not None and overlap.shape != (dimension, dimension):
            raise BundleError("overlap matrix dimensions disagree with the bundle manifest")

        model_name = model_info.get("name")
        if not isinstance(model_name, str):
            raise BundleError("bundle model name must be a string")
        model = Hamiltonian.from_matrix(
            matrix,
            name=model_name,
            term_name="bundle Hamiltonian",
            overlap=overlap,
        )
        validation = model.validate(
            require_hermitian=True,
            tolerance=tolerance,
        )
        if not validation.valid:
            raise BundleError(
                "loaded Hamiltonian failed the Hermiticity audit: "
                + "; ".join(validation.errors)
            )
        return ImportedHamiltonian(
            hamiltonian=model,
            metadata=metadata,
            validation=validation,
        )
    except BundleError:
        raise
    except (
        OSError,
        zipfile.BadZipFile,
        KeyError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        OverflowError,
    ) as exc:
        raise BundleError(f"could not load QALC bundle {source}: {exc}") from exc


__all__ = [
    "BUNDLE_FORMAT",
    "BUNDLE_FORMAT_VERSION",
    "BundleError",
    "DEFAULT_MAX_UNCOMPRESSED_BYTES",
    "load_model_bundle",
    "save_model_bundle",
]
