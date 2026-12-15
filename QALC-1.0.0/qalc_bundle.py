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
import re
from pathlib import Path
from numbers import Real
import tempfile
from typing import Any
import zipfile

import numpy as np
from scipy import sparse

from qalc_hamiltonian import Hamiltonian, HamiltonianError
from qalc_integrations import ImportedHamiltonian


BUNDLE_FORMAT = "qalc-model-bundle"
BUNDLE_FORMAT_VERSION = 2
DEFAULT_MAX_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
_MAX_MANIFEST_BYTES = 1 * 1024 * 1024


class BundleError(ValueError):
    """Raised when a QALC bundle cannot be safely saved or loaded."""


def _reject_json_constant(constant: str) -> None:
    """Reject JavaScript-style NaN and infinity tokens in JSON manifests."""
    raise ValueError(f"non-standard JSON constant {constant!r} is not permitted")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object while rejecting duplicate keys at every nesting level."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r} is not permitted")
        result[key] = value
    return result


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


def _npz_uncompressed_size(payload: bytes) -> int:
    """Return the expanded member size of an internally generated NPZ payload."""
    with zipfile.ZipFile(BytesIO(payload), mode="r") as archive:
        return sum(info.file_size for info in archive.infolist())


def _sha256(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def _manifest_sha256(manifest: dict[str, Any]) -> str:
    """Hash canonical manifest content while excluding its integrity block."""
    payload = {key: value for key, value in manifest.items() if key != "integrity"}
    return _sha256(_strict_json_bytes(payload))


def _auxiliary_npz_bytes(array: np.ndarray) -> bytes:
    buffer = BytesIO()
    np.savez_compressed(buffer, data=np.asarray(array))
    return buffer.getvalue()


def _load_auxiliary_npz_bytes(
    payload: bytes,
    *,
    max_uncompressed_bytes: int,
    label: str,
) -> np.ndarray:
    """Load exactly one numeric NPY member from an auxiliary NPZ payload."""
    try:
        with zipfile.ZipFile(BytesIO(payload), mode="r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if names != ["data.npy"]:
                raise BundleError(
                    f"{label} must be a canonical auxiliary NPZ containing only data.npy"
                )
            total_size = sum(info.file_size for info in infos)
            if total_size > max_uncompressed_bytes:
                raise BundleError(
                    f"{label} expands to {total_size} bytes, exceeding "
                    f"max_uncompressed_bytes={max_uncompressed_bytes}"
                )
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            if not isinstance(archive, np.lib.npyio.NpzFile) or archive.files != ["data"]:
                raise BundleError(f"{label} has an invalid auxiliary-array payload")
            array = np.asarray(archive["data"])
        if array.ndim < 1 or array.ndim > 5 or any(d < 1 for d in array.shape):
            raise BundleError(f"{label} has an unsupported array shape")
        if array.dtype.kind not in "iufc" or not np.all(np.isfinite(array)):
            raise BundleError(f"{label} must contain finite numeric values")
        return array
    except BundleError:
        raise
    except (OSError, zipfile.BadZipFile, ValueError, KeyError) as exc:
        raise BundleError(f"{label} is not a valid auxiliary NPZ array: {exc}") from exc


def _load_sparse_npz_bytes(
    payload: bytes,
    *,
    max_uncompressed_bytes: int,
    label: str,
    allowed_formats: tuple[str, ...] = ("csr",),
):
    """Validate CSR/CSC array structure and expanded size before constructing CSR."""
    try:
        with zipfile.ZipFile(BytesIO(payload), mode="r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            expected = {"indices.npy", "indptr.npy", "format.npy", "shape.npy", "data.npy"}
            if len(names) != len(set(names)) or set(names) != expected:
                raise BundleError(f"{label} is not a canonical sparse NPZ matrix")
            total_size = sum(info.file_size for info in infos)
            if total_size > max_uncompressed_bytes:
                raise BundleError(
                    f"{label} expands to {total_size} bytes, exceeding "
                    f"max_uncompressed_bytes={max_uncompressed_bytes}"
                )

        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            if not isinstance(archive, np.lib.npyio.NpzFile) or set(archive.files) != {
                "indices", "indptr", "format", "shape", "data"
            }:
                raise BundleError(f"{label} is not a canonical sparse NPZ matrix")
            format_array = np.asarray(archive["format"])
            shape = np.asarray(archive["shape"])
            data = np.asarray(archive["data"])
            indices = np.asarray(archive["indices"])
            indptr = np.asarray(archive["indptr"])

        format_value = format_array.item() if format_array.shape == () else None
        if isinstance(format_value, bytes):
            try:
                format_value = format_value.decode("ascii")
            except UnicodeDecodeError as exc:
                raise BundleError(f"{label} has an invalid sparse format tag") from exc
        if not allowed_formats or any(value not in {"csr", "csc"} for value in allowed_formats):
            raise ValueError("allowed_formats must contain CSR and/or CSC")
        if format_value not in allowed_formats:
            expected_formats = " or ".join(value.upper() for value in allowed_formats)
            raise BundleError(f"{label} must declare {expected_formats} storage")
        if shape.shape != (2,) or shape.dtype.kind not in "iu":
            raise BundleError(f"{label} has an invalid sparse matrix shape")
        rows, columns = int(shape[0]), int(shape[1])
        if rows < 1 or columns < 1 or rows != columns:
            raise BundleError(f"{label} must describe a non-empty square matrix")
        major_dimension = rows if format_value == "csr" else columns
        minor_dimension = columns if format_value == "csr" else rows
        if major_dimension >= np.iinfo(np.intp).max:
            raise BundleError(f"{label} dimension exceeds the platform index range")

        if data.ndim != 1 or data.dtype.kind not in "iufc":
            raise BundleError(f"{label} data must be a one-dimensional numeric array")
        if not np.all(np.isfinite(data)):
            raise BundleError(f"{label} data contains non-finite values")
        if indices.ndim != 1 or indices.dtype.kind not in "iu":
            raise BundleError(f"{label} sparse indices must be a one-dimensional integer array")
        if indptr.ndim != 1 or indptr.dtype.kind not in "iu":
            raise BundleError(f"{label} sparse pointers must be a one-dimensional integer array")
        if indices.size != data.size:
            raise BundleError(f"{label} data and index lengths disagree")
        if indptr.shape != (major_dimension + 1,):
            raise BundleError(f"{label} pointer length disagrees with its matrix shape")
        if int(indptr[0]) != 0 or int(indptr[-1]) != data.size:
            raise BundleError(f"{label} pointers do not span the stored data")
        if np.any(indptr[1:] < indptr[:-1]) or np.any(indptr > data.size):
            raise BundleError(f"{label} pointers are not monotone and in range")
        if np.any(indices >= minor_dimension) or (
            indices.dtype.kind == "i" and np.any(indices < 0)
        ):
            raise BundleError(f"{label} contains an index outside matrix bounds")

        # QALC's matrix layer uses complex128 internally. Coalescing duplicate
        # sparse entries can overflow even when each stored value is finite.
        constructor = sparse.csr_matrix if format_value == "csr" else sparse.csc_matrix
        matrix = constructor(
            (
                np.asarray(data, dtype=np.complex128),
                np.asarray(indices, dtype=np.int64),
                np.asarray(indptr, dtype=np.int64),
            ),
            shape=(rows, columns),
            copy=True,
        ).tocsr(copy=True)
        with np.errstate(over="ignore", invalid="ignore"):
            matrix.sum_duplicates()
        matrix.eliminate_zeros()
        matrix.sort_indices()
        if not np.all(np.isfinite(matrix.data)):
            raise BundleError(f"{label} contains non-finite values after duplicate entries were combined")
        return matrix
    except BundleError:
        raise
    except (OSError, zipfile.BadZipFile, ValueError, KeyError, TypeError, EOFError) as exc:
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
        validation = model.validate(
            require_hermitian=True,
            check_overlap_positive_definite=True,
        )
        if not validation.valid:
            raise BundleError(
                "refusing to save an invalid Hamiltonian: " + "; ".join(validation.errors)
            )

        matrix_bytes = _sparse_npz_bytes(model.assemble(format="csr"))
        overlap_matrix = model.overlap
        overlap_bytes = None if overlap_matrix is None else _sparse_npz_bytes(overlap_matrix)
        auxiliary_payloads: dict[str, tuple[str, bytes]] = {}
        auxiliary_specs: dict[str, dict[str, Any]] = {}
        total_auxiliary_bytes = 0
        for name, array in imported.auxiliary_arrays.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
                raise BundleError(f"invalid auxiliary array name: {name!r}")
            total_auxiliary_bytes += int(array.nbytes)
            if total_auxiliary_bytes > DEFAULT_MAX_UNCOMPRESSED_BYTES:
                raise BundleError(
                    "auxiliary arrays exceed the default 256 MiB expanded-size budget"
                )
            member = f"auxiliary/{name}.npz"
            payload = _auxiliary_npz_bytes(array)
            auxiliary_payloads[name] = (member, payload)
            auxiliary_specs[name] = {
                "file": member,
                "shape": [int(dimension) for dimension in array.shape],
                "dtype": array.dtype.str,
                "sha256": _sha256(payload),
            }

        nested_payloads = [("Hamiltonian matrix", matrix_bytes)]
        if overlap_bytes is not None:
            nested_payloads.append(("overlap matrix", overlap_bytes))
        nested_payloads.extend(
            (f"auxiliary array {name!r}", payload)
            for name, (_, payload) in auxiliary_payloads.items()
        )
        for label, payload in nested_payloads:
            expanded_size = _npz_uncompressed_size(payload)
            if expanded_size > DEFAULT_MAX_UNCOMPRESSED_BYTES:
                raise BundleError(
                    f"{label} expands to {expanded_size} bytes, exceeding "
                    f"the default {DEFAULT_MAX_UNCOMPRESSED_BYTES}-byte nested-payload limit"
                )

        metadata_bytes = _strict_json_bytes(dict(imported.metadata))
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
            "auxiliary_arrays": auxiliary_specs,
            "source_validation": validation.to_dict(),
            "integrity": {
                "metadata_sha256": _sha256(metadata_bytes),
                "hamiltonian_sha256": _sha256(matrix_bytes),
                "overlap_sha256": None if overlap_bytes is None else _sha256(overlap_bytes),
            },
        }
        manifest["integrity"]["manifest_sha256"] = _manifest_sha256(manifest)
        manifest_bytes = _strict_json_bytes(manifest)
        if len(manifest_bytes) > _MAX_MANIFEST_BYTES:
            raise BundleError("bundle manifest exceeds the 1 MiB safety limit")
        outer_expanded_size = (
            len(manifest_bytes)
            + len(matrix_bytes)
            + (0 if overlap_bytes is None else len(overlap_bytes))
            + sum(len(payload) for _, payload in auxiliary_payloads.values())
        )
        if outer_expanded_size > DEFAULT_MAX_UNCOMPRESSED_BYTES:
            raise BundleError(
                f"bundle expands to {outer_expanded_size} bytes, exceeding "
                f"the default {DEFAULT_MAX_UNCOMPRESSED_BYTES}-byte bundle limit"
            )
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
            for member, payload in auxiliary_payloads.values():
                archive.writestr(member, payload)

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
    if isinstance(hermiticity_tolerance, (bool, np.bool_)) or not isinstance(
        hermiticity_tolerance, Real
    ):
        raise BundleError(
            "hermiticity_tolerance must be a real number, not a boolean"
        )
    tolerance = float(hermiticity_tolerance)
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
            total_size = sum(info.file_size for info in infos)
            if total_size > int(max_uncompressed_bytes):
                raise BundleError(
                    f"bundle expands to {total_size} bytes, exceeding "
                    f"max_uncompressed_bytes={max_uncompressed_bytes}"
                )
            manifest_info = archive.getinfo("manifest.json")
            if manifest_info.file_size > _MAX_MANIFEST_BYTES:
                raise BundleError("bundle manifest exceeds the 1 MiB safety limit")

            manifest = json.loads(
                archive.read("manifest.json").decode("utf-8"),
                parse_constant=_reject_json_constant,
                object_pairs_hook=_unique_json_object,
            )
            if not isinstance(manifest, dict):
                raise BundleError("bundle manifest root must be a JSON object")
            if manifest.get("format") != BUNDLE_FORMAT:
                raise BundleError("file is not a QALC model bundle")
            format_version = manifest.get("format_version")
            if (
                isinstance(format_version, bool)
                or not isinstance(format_version, int)
                or format_version not in (1, BUNDLE_FORMAT_VERSION)
            ):
                raise BundleError(
                    f"unsupported QALC bundle version: {format_version!r}"
                )

            model_info = manifest.get("model")
            metadata = manifest.get("metadata")
            integrity = manifest.get("integrity")
            if not isinstance(model_info, dict) or not isinstance(metadata, dict) or not isinstance(integrity, dict):
                raise BundleError("bundle manifest is missing model, metadata, or integrity objects")
            if "manifest_sha256" in integrity:
                manifest_digest = integrity["manifest_sha256"]
                if not isinstance(manifest_digest, str) or not re.fullmatch(
                    r"[0-9a-f]{64}", manifest_digest
                ):
                    raise BundleError("invalid manifest checksum")
                if manifest_digest != _manifest_sha256(manifest):
                    raise BundleError("manifest checksum mismatch")
            elif "metadata_sha256" in integrity:
                # Read compatibility for version-2 bundles saved before the
                # full-manifest checksum was introduced.
                metadata_digest = integrity["metadata_sha256"]
                if not isinstance(metadata_digest, str) or not re.fullmatch(
                    r"[0-9a-f]{64}", metadata_digest
                ):
                    raise BundleError("invalid metadata checksum")
                if metadata_digest != _sha256(_strict_json_bytes(metadata)):
                    raise BundleError("metadata checksum mismatch")

            auxiliary_manifest = manifest.get(
                "auxiliary_arrays",
                {} if format_version == 1 else None,
            )
            if not isinstance(auxiliary_manifest, dict):
                raise BundleError("bundle auxiliary_arrays must be an object")
            if format_version == 1 and "auxiliary_arrays" in manifest:
                raise BundleError("version-1 bundles cannot declare auxiliary arrays")
            auxiliary_files: dict[str, dict[str, Any]] = {}
            total_auxiliary_expanded_bytes = 0
            for name, descriptor in auxiliary_manifest.items():
                if not isinstance(name, str) or not re.fullmatch(
                    r"[a-z][a-z0-9_]{0,63}", name
                ):
                    raise BundleError(f"invalid auxiliary array name: {name!r}")
                if not isinstance(descriptor, dict):
                    raise BundleError(f"auxiliary array {name!r} descriptor must be an object")
                expected_file = f"auxiliary/{name}.npz"
                if descriptor.get("file") != expected_file:
                    raise BundleError(f"unsupported auxiliary array path for {name!r}")
                shape = descriptor.get("shape")
                if (
                    not isinstance(shape, list)
                    or not 1 <= len(shape) <= 5
                    or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in shape)
                ):
                    raise BundleError(f"invalid auxiliary array shape for {name!r}")
                dtype = descriptor.get("dtype")
                if not isinstance(dtype, str) or len(dtype) > 32:
                    raise BundleError(f"invalid auxiliary array dtype for {name!r}")
                try:
                    dtype_object = np.dtype(dtype)
                except (TypeError, ValueError) as exc:
                    raise BundleError(
                        f"invalid auxiliary array dtype for {name!r}"
                    ) from exc
                if dtype_object.kind not in "iufc":
                    raise BundleError(
                        f"auxiliary array {name!r} must have a real or complex numeric dtype"
                    )
                estimated_bytes = int(dtype_object.itemsize)
                for dimension in shape:
                    estimated_bytes *= dimension
                    if estimated_bytes > int(max_uncompressed_bytes):
                        raise BundleError(
                            f"auxiliary array {name!r} exceeds max_uncompressed_bytes"
                        )
                total_auxiliary_expanded_bytes += estimated_bytes
                if total_auxiliary_expanded_bytes > int(max_uncompressed_bytes):
                    raise BundleError(
                        "auxiliary arrays collectively exceed max_uncompressed_bytes"
                    )
                digest = descriptor.get("sha256")
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise BundleError(f"invalid auxiliary array checksum for {name!r}")
                auxiliary_files[name] = descriptor

            expected_names = {"manifest.json", "hamiltonian.npz"}
            if model_info.get("overlap_file") == "overlap.npz":
                expected_names.add("overlap.npz")
            expected_names.update(
                descriptor["file"] for descriptor in auxiliary_files.values()
            )
            if set(names) != expected_names:
                unexpected = set(names) - expected_names
                missing = expected_names - set(names)
                details = []
                if unexpected:
                    details.append("unexpected: " + ", ".join(sorted(unexpected)))
                if missing:
                    details.append("missing: " + ", ".join(sorted(missing)))
                raise BundleError(
                    "bundle archive entries disagree with its manifest (" + "; ".join(details) + ")"
                )
            if model_info.get("matrix_format") != "scipy-csr-npz":
                raise BundleError("unsupported Hamiltonian matrix format")
            if model_info.get("matrix_file") != "hamiltonian.npz":
                raise BundleError("unsupported Hamiltonian matrix path")

            matrix_bytes = archive.read("hamiltonian.npz")
            if integrity.get("hamiltonian_sha256") != _sha256(matrix_bytes):
                raise BundleError("Hamiltonian matrix checksum mismatch")
            auxiliary_payloads: dict[str, bytes] = {}
            for name, descriptor in auxiliary_files.items():
                payload = archive.read(descriptor["file"])
                if descriptor["sha256"] != _sha256(payload):
                    raise BundleError(f"auxiliary array checksum mismatch for {name!r}")
                auxiliary_payloads[name] = payload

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
        auxiliary_arrays: dict[str, np.ndarray] = {}
        for name, descriptor in auxiliary_files.items():
            array = _load_auxiliary_npz_bytes(
                auxiliary_payloads[name],
                max_uncompressed_bytes=int(max_uncompressed_bytes),
                label=f"auxiliary array {name!r}",
            )
            if array.shape != tuple(descriptor["shape"]):
                raise BundleError(f"auxiliary array {name!r} shape disagrees with the manifest")
            if array.dtype.str != descriptor["dtype"]:
                raise BundleError(f"auxiliary array {name!r} dtype disagrees with the manifest")
            auxiliary_arrays[name] = array

        model = Hamiltonian.from_matrix(
            matrix,
            name=model_name,
            term_name="bundle Hamiltonian",
            overlap=overlap,
        )
        validation = model.validate(
            require_hermitian=True,
            tolerance=tolerance,
            check_overlap_positive_definite=True,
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
            auxiliary_arrays=auxiliary_arrays,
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
