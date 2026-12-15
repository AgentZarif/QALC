"""Tests for portable QALC model bundles."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile
from unittest.mock import patch

import numpy as np
from scipy import sparse

from qalc_bundle import (
    BundleError,
    _load_sparse_npz_bytes,
    load_model_bundle,
    save_model_bundle,
)
from qalc_hamiltonian import Hamiltonian, HamiltonianTerm
from qalc_integrations import (
    ImportedHamiltonian,
    parse_wannier90_hr,
)


def _imported_with_overlap() -> ImportedHamiltonian:
    hamiltonian = Hamiltonian(
        2,
        [
            HamiltonianTerm("onsite", np.diag([1.0, 2.0])),
            HamiltonianTerm("hopping", np.asarray([[0.0, 0.25], [0.25, 0.0]])),
        ],
        overlap=np.asarray([[1.0, 0.05], [0.05, 1.0]]),
        name="two-orbital non-orthogonal model",
    )
    validation = hamiltonian.validate()
    return ImportedHamiltonian(
        hamiltonian=hamiltonian,
        metadata={
            "provider": "QALC test fixture",
            "energy_unit": "eV",
            "basis_order": ["orbital-a", "orbital-b"],
            "parameters": {"hopping": 0.25},
        },
        validation=validation,
    )


def _replace_bundle_manifest(path: Path, payload: bytes) -> None:
    """Replace only the manifest bytes while preserving the other ZIP members."""
    with ZipFile(path, "r") as source:
        entries = {name: source.read(name) for name in source.namelist()}
    entries["manifest.json"] = payload
    with ZipFile(path, "w", compression=ZIP_STORED) as destination:
        for name, member_payload in entries.items():
            destination.writestr(name, member_payload)


class BundleRoundTripTests(unittest.TestCase):
    def test_round_trip_preserves_matrix_overlap_and_metadata(self) -> None:
        original = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.qalc"
            saved_path = save_model_bundle(original, path)
            loaded = load_model_bundle(saved_path)

        np.testing.assert_allclose(
            loaded.hamiltonian.assemble(format="dense"),
            original.hamiltonian.assemble(format="dense"),
            atol=1e-14,
        )
        np.testing.assert_allclose(
            loaded.hamiltonian.overlap.toarray(),
            original.hamiltonian.overlap.toarray(),
            atol=1e-14,
        )
        self.assertEqual(loaded.metadata, original.metadata)
        self.assertTrue(loaded.validation.valid)
        result = loaded.hamiltonian.eigenpairs(k=2)
        self.assertEqual(result.eigenvalues.shape, (2,))

    def test_round_trip_preserves_auxiliary_arrays(self) -> None:
        original = _imported_with_overlap()
        with_auxiliary = ImportedHamiltonian(
            hamiltonian=original.hamiltonian,
            metadata=original.metadata,
            validation=original.validation,
            auxiliary_arrays={
                "position_operator": np.asarray([[[0.1 + 0.2j, 0.0], [0.0, 0.3]]]),
                "r_vectors": np.asarray([[0, 0, 0]], dtype=np.int64),
            },
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "with_auxiliary.qalc"
            save_model_bundle(with_auxiliary, path)
            loaded = load_model_bundle(path)
            with ZipFile(path, "r") as archive:
                manifest = json.loads(archive.read("manifest.json"))
        self.assertEqual(manifest["format_version"], 2)
        self.assertEqual(
            set(loaded.auxiliary_arrays),
            {"position_operator", "r_vectors"},
        )
        np.testing.assert_array_equal(
            loaded.auxiliary_arrays["position_operator"],
            with_auxiliary.auxiliary_arrays["position_operator"],
        )
        np.testing.assert_array_equal(
            loaded.auxiliary_arrays["r_vectors"],
            with_auxiliary.auxiliary_arrays["r_vectors"],
        )

    def test_loader_remains_compatible_with_version_one_bundles(self) -> None:
        original = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy_v1.qalc"
            save_model_bundle(original, path)
            with ZipFile(path, "r") as archive:
                entries = {name: archive.read(name) for name in archive.namelist()}
            manifest = json.loads(entries["manifest.json"])
            manifest["format_version"] = 1
            manifest.pop("auxiliary_arrays", None)
            manifest["integrity"].pop("manifest_sha256", None)
            manifest["integrity"].pop("metadata_sha256", None)
            entries["manifest.json"] = json.dumps(manifest).encode("utf-8")
            with ZipFile(path, "w", compression=ZIP_STORED) as archive:
                for name, payload in entries.items():
                    archive.writestr(name, payload)
            loaded = load_model_bundle(path)
        self.assertEqual(loaded.metadata, original.metadata)
        self.assertEqual(loaded.auxiliary_arrays, {})
        np.testing.assert_allclose(
            loaded.hamiltonian.assemble(format="dense"),
            original.hamiltonian.assemble(format="dense"),
        )

    def test_save_rejects_bundle_larger_than_loader_default_budget(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "over-budget.qalc"
            with patch("qalc_bundle.DEFAULT_MAX_UNCOMPRESSED_BYTES", 1500):
                with self.assertRaisesRegex(BundleError, "bundle expands to"):
                    save_model_bundle(imported, path)
            self.assertFalse(path.exists())

    def test_save_rejects_nested_npz_payload_larger_than_loader_budget(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "over-expanded.qalc"
            with patch("qalc_bundle.DEFAULT_MAX_UNCOMPRESSED_BYTES", 500):
                with self.assertRaisesRegex(BundleError, "Hamiltonian matrix expands to"):
                    save_model_bundle(imported, path)
            self.assertFalse(path.exists())

    def test_save_rejects_manifest_over_one_megabyte(self) -> None:
        original = _imported_with_overlap()
        oversized = ImportedHamiltonian(
            hamiltonian=original.hamiltonian,
            metadata={**original.metadata, "large_note": "x" * (1024 * 1024)},
            validation=original.validation,
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "oversized.qalc"
            with self.assertRaisesRegex(BundleError, "manifest exceeds"):
                save_model_bundle(oversized, path)
            self.assertFalse(path.exists())

    def test_loader_rejects_tampered_auxiliary_array(self) -> None:
        original = _imported_with_overlap()
        model = ImportedHamiltonian(
            hamiltonian=original.hamiltonian,
            metadata=original.metadata,
            validation=original.validation,
            auxiliary_arrays={"position_operator": np.asarray([1.0, 2.0])},
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tampered_aux.qalc"
            save_model_bundle(model, path)
            with ZipFile(path, "r") as source:
                entries = {name: source.read(name) for name in source.namelist()}
            entries["auxiliary/position_operator.npz"] += b"tampered"
            with ZipFile(path, "w", compression=ZIP_STORED) as destination:
                for name, payload in entries.items():
                    destination.writestr(name, payload)
            with self.assertRaisesRegex(BundleError, "auxiliary array checksum"):
                load_model_bundle(path)

    def test_round_trip_preserves_small_scale_positive_overlap_metric(self) -> None:
        scale = 1.0e-14
        overlap = scale * sparse.identity(257, format="csr")
        hamiltonian = 2.0 * overlap
        model = Hamiltonian.from_matrix(
            hamiltonian,
            overlap=overlap,
            name="small-scale generalized model",
        )
        imported = ImportedHamiltonian(
            hamiltonian=model,
            metadata={"provider": "scale-invariance fixture"},
            validation=model.validate(),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "small_scale.qalc"
            save_model_bundle(imported, path)
            loaded = load_model_bundle(path)

        self.assertTrue(loaded.validation.valid, loaded.validation.to_dict())
        self.assertAlmostEqual(
            loaded.validation.overlap_min_eigenvalue or 0.0,
            scale,
            delta=1.0e-25,
        )
        self.assertTrue(
            any("numerical estimate" in warning for warning in loaded.validation.warnings)
        )

    def test_round_trip_without_overlap(self) -> None:
        hr = parse_wannier90_hr("""Fixture
1
3
1 1 1
0 0 0 1 1 2.0 0.0
1 0 0 1 1 -1.0 0.0
-1 0 0 1 1 -1.0 0.0
""")
        original = hr.to_qalc([0.125, 0.0, 0.0])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "wannier.qalc"
            save_model_bundle(original, path)
            loaded = load_model_bundle(path)
        self.assertIsNone(loaded.hamiltonian.overlap)
        self.assertEqual(loaded.metadata["provider"], "Wannier90")
        np.testing.assert_allclose(
            loaded.hamiltonian.assemble(format="dense"),
            original.hamiltonian.assemble(format="dense"),
        )

    def test_bundle_refuses_existing_destination_by_default(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "existing.qalc"
            path.write_bytes(b"do not overwrite")
            with self.assertRaises(BundleError):
                save_model_bundle(imported, path)
            self.assertEqual(path.read_bytes(), b"do not overwrite")

    def test_explicit_overwrite_replaces_existing_bundle(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "existing.qalc"
            path.write_bytes(b"old")
            save_model_bundle(imported, path, overwrite=True)
            loaded = load_model_bundle(path)
        self.assertTrue(loaded.validation.valid)


    def test_loader_remains_compatible_with_version_two_metadata_checksum(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metadata_checksum_v2.qalc"
            save_model_bundle(imported, path)
            with ZipFile(path, "r") as archive:
                manifest = json.loads(archive.read("manifest.json"))
            manifest["integrity"].pop("manifest_sha256", None)
            canonical_metadata = json.dumps(
                imported.metadata,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            manifest["integrity"]["metadata_sha256"] = sha256(canonical_metadata).hexdigest()
            _replace_bundle_manifest(path, json.dumps(manifest).encode("utf-8"))
            loaded = load_model_bundle(path)
        self.assertEqual(loaded.metadata, imported.metadata)

    def test_loader_remains_compatible_with_legacy_version_two_without_metadata_checksum(self) -> None:
        original = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy_v2.qalc"
            save_model_bundle(original, path)
            with ZipFile(path, "r") as archive:
                manifest = json.loads(archive.read("manifest.json"))
            manifest["integrity"].pop("manifest_sha256", None)
            manifest["integrity"].pop("metadata_sha256", None)
            _replace_bundle_manifest(path, json.dumps(manifest).encode("utf-8"))
            loaded = load_model_bundle(path)
        self.assertEqual(loaded.metadata, original.metadata)
        np.testing.assert_allclose(
            loaded.hamiltonian.assemble(format="dense"),
            original.hamiltonian.assemble(format="dense"),
        )

    def test_bundle_records_canonical_manifest_checksum(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest_checksum.qalc"
            save_model_bundle(imported, path)
            with ZipFile(path, "r") as archive:
                manifest = json.loads(archive.read("manifest.json"))
        digest = manifest["integrity"]["manifest_sha256"]
        self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertNotIn("metadata_sha256", manifest["integrity"])

    def test_loader_rejects_modified_metadata_with_stale_manifest_checksum(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "modified_metadata.qalc"
            save_model_bundle(imported, path)
            with ZipFile(path, "r") as archive:
                manifest = json.loads(archive.read("manifest.json"))
            manifest["metadata"]["provider"] = "silently modified provider"
            _replace_bundle_manifest(path, json.dumps(manifest).encode("utf-8"))
            with self.assertRaisesRegex(BundleError, "manifest checksum mismatch"):
                load_model_bundle(path)

    def test_loader_rejects_modified_model_name_with_stale_manifest_checksum(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "modified_model_name.qalc"
            save_model_bundle(imported, path)
            with ZipFile(path, "r") as archive:
                manifest = json.loads(archive.read("manifest.json"))
            manifest["model"]["name"] = "silently renamed model"
            _replace_bundle_manifest(path, json.dumps(manifest).encode("utf-8"))
            with self.assertRaisesRegex(BundleError, "manifest checksum mismatch"):
                load_model_bundle(path)


class BundleRejectionTests(unittest.TestCase):
    def test_loader_rejects_boolean_hermiticity_tolerance(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.qalc"
            save_model_bundle(imported, path)
            for invalid_tolerance in (True, False, np.bool_(True)):
                with self.subTest(tolerance=invalid_tolerance):
                    with self.assertRaisesRegex(BundleError, "real number, not a boolean"):
                        load_model_bundle(path, hermiticity_tolerance=invalid_tolerance)

    def test_rejects_nonstandard_json_numeric_constants(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "nonfinite_metadata.qalc"
            save_model_bundle(imported, path)
            with ZipFile(path, "r") as archive:
                entries = {name: archive.read(name) for name in archive.namelist()}
            manifest = json.loads(entries["manifest.json"])
            manifest["metadata"]["invalid_number"] = float("nan")
            _replace_bundle_manifest(path, json.dumps(manifest).encode("utf-8"))
            with self.assertRaisesRegex(BundleError, "non-standard JSON constant"):
                load_model_bundle(path)

    def test_rejects_duplicate_json_object_keys(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "duplicate_manifest_key.qalc"
            save_model_bundle(imported, path)
            with ZipFile(path, "r") as archive:
                entries = {name: archive.read(name) for name in archive.namelist()}
            manifest = json.loads(entries["manifest.json"])
            manifest_text = json.dumps(
                manifest,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            metadata_text = json.dumps(
                manifest["metadata"],
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            duplicate_metadata = '{"provider":"first","provider":"second"}'
            target = '"metadata":' + metadata_text
            self.assertIn(target, manifest_text)
            duplicate_text = manifest_text.replace(
                target,
                '"metadata":' + duplicate_metadata,
                1,
            )
            _replace_bundle_manifest(path, duplicate_text.encode("utf-8"))
            with self.assertRaisesRegex(BundleError, "duplicate JSON object key"):
                load_model_bundle(path)

    def test_rejects_checksum_mismatch(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.qalc"
            save_model_bundle(imported, path)
            with ZipFile(path, "r") as source:
                entries = {name: source.read(name) for name in source.namelist()}
            entries["hamiltonian.npz"] += b"tampered"
            with ZipFile(path, "w", compression=ZIP_STORED) as destination:
                for name, payload in entries.items():
                    destination.writestr(name, payload)
            with self.assertRaises(BundleError):
                load_model_bundle(path)

    def test_rejects_unsupported_manifest_version(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.qalc"
            save_model_bundle(imported, path)
            with ZipFile(path, "r") as source:
                entries = {name: source.read(name) for name in source.namelist()}
            manifest = json.loads(entries["manifest.json"])
            manifest["format_version"] = 999
            entries["manifest.json"] = json.dumps(manifest).encode("utf-8")
            with ZipFile(path, "w", compression=ZIP_STORED) as destination:
                for name, payload in entries.items():
                    destination.writestr(name, payload)
            with self.assertRaises(BundleError):
                load_model_bundle(path)

    def test_save_rejects_large_indefinite_overlap_matrix(self) -> None:
        overlap = sparse.diags(
            np.concatenate([np.ones(256), np.asarray([-0.1])]),
            format="csr",
        )
        model = Hamiltonian.from_matrix(sparse.identity(257, format="csr"), overlap=overlap)
        imported = ImportedHamiltonian(
            hamiltonian=model,
            metadata={"provider": "large-overlap fixture"},
            validation=model.validate(),
        )
        self.assertTrue(imported.validation.valid)
        self.assertTrue(imported.validation.warnings)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "indefinite.qalc"
            with self.assertRaisesRegex(BundleError, "not positive definite"):
                save_model_bundle(imported, path)
            self.assertFalse(path.exists())

    def test_loader_rejects_large_indefinite_overlap_even_with_updated_checksum(self) -> None:
        overlap = sparse.identity(257, format="csr")
        model = Hamiltonian.from_matrix(
            sparse.identity(257, format="csr"),
            overlap=overlap,
        )
        imported = ImportedHamiltonian(
            hamiltonian=model,
            metadata={"provider": "large-overlap fixture"},
            validation=model.validate(),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tampered_overlap.qalc"
            save_model_bundle(imported, path)
            with ZipFile(path, "r") as source:
                entries = {name: source.read(name) for name in source.namelist()}

            bad_overlap = sparse.diags(
                np.concatenate([np.ones(256), np.asarray([-0.1])]),
                format="csr",
            )
            payload_buffer = BytesIO()
            sparse.save_npz(payload_buffer, bad_overlap, compressed=True)
            overlap_payload = payload_buffer.getvalue()
            manifest = json.loads(entries["manifest.json"])
            manifest["integrity"]["overlap_sha256"] = sha256(overlap_payload).hexdigest()
            entries["overlap.npz"] = overlap_payload
            entries["manifest.json"] = json.dumps(
                manifest,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            with ZipFile(path, "w", compression=ZIP_STORED) as destination:
                for name, member_payload in entries.items():
                    destination.writestr(name, member_payload)

            with self.assertRaisesRegex(BundleError, "not positive definite"):
                load_model_bundle(path)

    def test_sparse_npz_loader_accepts_csc_and_preserves_values(self) -> None:
        payload = BytesIO()
        np.savez_compressed(
            payload,
            format=np.asarray("csc"),
            shape=np.asarray([2, 2], dtype=np.int64),
            data=np.asarray([1.0, 2.0, 3.0]),
            indices=np.asarray([0, 1, 1], dtype=np.int32),
            indptr=np.asarray([0, 2, 3], dtype=np.int32),
        )
        matrix = _load_sparse_npz_bytes(
            payload.getvalue(),
            max_uncompressed_bytes=1024 * 1024,
            label="CSC test matrix",
            allowed_formats=("csr", "csc"),
        )
        self.assertTrue(sparse.isspmatrix_csr(matrix))
        np.testing.assert_array_equal(
            matrix.toarray(),
            np.asarray([[1.0, 0.0], [2.0, 3.0]], dtype=np.complex128),
        )

    def test_sparse_npz_loader_rejects_csc_duplicate_sum_overflow(self) -> None:
        payload = BytesIO()
        np.savez_compressed(
            payload,
            format=np.asarray("csc"),
            shape=np.asarray([2, 2], dtype=np.int64),
            data=np.asarray([1.0e308, 1.0e308], dtype=np.float64),
            indices=np.asarray([0, 0], dtype=np.int32),
            indptr=np.asarray([0, 2, 2], dtype=np.int32),
        )
        with self.assertRaisesRegex(
            BundleError,
            "non-finite values after duplicate entries were combined",
        ):
            _load_sparse_npz_bytes(
                payload.getvalue(),
                max_uncompressed_bytes=1024 * 1024,
                label="CSC overflow test matrix",
                allowed_formats=("csr", "csc"),
            )

    def test_loader_rejects_out_of_bounds_sparse_csr_index(self) -> None:
        model = Hamiltonian.from_matrix(sparse.identity(257, format="csr"))
        imported = ImportedHamiltonian(
            hamiltonian=model,
            metadata={"provider": "malformed CSR fixture"},
            validation=model.validate(),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad_csr.qalc"
            save_model_bundle(imported, path)
            with ZipFile(path, "r") as source:
                entries = {name: source.read(name) for name in source.namelist()}

            malformed = BytesIO()
            np.savez_compressed(
                malformed,
                format=np.asarray("csr"),
                shape=np.asarray([257, 257], dtype=np.int64),
                data=np.asarray([1.0]),
                indices=np.asarray([257], dtype=np.int32),
                indptr=np.concatenate(
                    [np.asarray([0], dtype=np.int32), np.ones(257, dtype=np.int32)]
                ),
            )
            matrix_payload = malformed.getvalue()
            manifest = json.loads(entries["manifest.json"])
            manifest["integrity"]["hamiltonian_sha256"] = sha256(matrix_payload).hexdigest()
            entries["hamiltonian.npz"] = matrix_payload
            entries["manifest.json"] = json.dumps(
                manifest,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            with ZipFile(path, "w", compression=ZIP_STORED) as destination:
                for name, member_payload in entries.items():
                    destination.writestr(name, member_payload)

            with self.assertRaisesRegex(BundleError, "index outside matrix bounds"):
                load_model_bundle(path)

    def test_loader_rejects_malformed_csr_pointer_and_array_contracts(self) -> None:
        cases = (
            ("nonmonotone pointers", "not monotone and in range"),
            ("data-index length mismatch", "lengths disagree"),
            ("non-integer indices", "one-dimensional integer array"),
            ("non-finite stored data", "non-finite values"),
        )
        for label, expected_error in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temporary:
                model = Hamiltonian.from_matrix(sparse.identity(257, format="csr"))
                imported = ImportedHamiltonian(
                    hamiltonian=model,
                    metadata={"provider": "malformed CSR fixture"},
                    validation=model.validate(),
                )
                path = Path(temporary) / "malformed_csr.qalc"
                save_model_bundle(imported, path)
                with ZipFile(path, "r") as source:
                    entries = {name: source.read(name) for name in source.namelist()}

                data = np.ones(257, dtype=np.float64)
                indices = np.arange(257, dtype=np.int32)
                indptr = np.arange(258, dtype=np.int32)
                if label == "nonmonotone pointers":
                    indptr[50] = indptr[49] - 1
                elif label == "data-index length mismatch":
                    data = data[:-1]
                elif label == "non-integer indices":
                    indices = indices.astype(np.float64)
                elif label == "non-finite stored data":
                    data[100] = np.inf

                malformed = BytesIO()
                np.savez_compressed(
                    malformed,
                    format=np.asarray("csr"),
                    shape=np.asarray([257, 257], dtype=np.int64),
                    data=data,
                    indices=indices,
                    indptr=indptr,
                )
                matrix_payload = malformed.getvalue()
                manifest = json.loads(entries["manifest.json"])
                manifest["integrity"]["hamiltonian_sha256"] = sha256(
                    matrix_payload
                ).hexdigest()
                entries["hamiltonian.npz"] = matrix_payload
                entries["manifest.json"] = json.dumps(
                    manifest,
                    ensure_ascii=False,
                    allow_nan=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                with ZipFile(path, "w", compression=ZIP_STORED) as destination:
                    for name, member_payload in entries.items():
                        destination.writestr(name, member_payload)

                with self.assertRaisesRegex(BundleError, expected_error):
                    load_model_bundle(path)

    def test_rejects_unexpected_archive_entry(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.qalc"
            save_model_bundle(imported, path)
            with ZipFile(path, "a") as archive:
                archive.writestr("../escape.txt", b"not allowed")
            with self.assertRaises(BundleError):
                load_model_bundle(path)

    def test_rejects_uncompressed_size_over_limit(self) -> None:
        imported = _imported_with_overlap()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.qalc"
            save_model_bundle(imported, path)
            with self.assertRaises(BundleError):
                load_model_bundle(path, max_uncompressed_bytes=10)

    def test_rejects_non_bundle_zip_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "other.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("readme.txt", b"not a QALC file")
            with self.assertRaises(BundleError):
                load_model_bundle(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
