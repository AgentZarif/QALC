"""Regression tests for the local content-addressed artifact store."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor

import qalc_cli
from qalc_engines.artifacts import create_artifact
from qalc_engines.artifact_store import (
    ArtifactStore,
    ArtifactStoreError,
    STORE_SCHEMA,
    STORE_SCHEMA_VERSION,
)


def _put_artifact_in_process(root: str, artifact: dict) -> dict:
    return ArtifactStore(root).put(artifact)


def sample_artifact(*, artifact_id="store-spectrum-01", energies=(-0.2, 0.0, 0.2)):
    return create_artifact(
        artifact_id=artifact_id,
        artifact_type="qalc.spectrum",
        producer={"engine_id": "qalc-core", "engine_version": "2.0.0"},
        scientific_context={"units": {"energy": "eV"}},
        payload={"energy_values": list(energies)},
        provenance={"source_result_sha256": "a" * 64},
        created_at_utc="2026-12-20T00:00:00+00:00",
    )


class ArtifactStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "research-store"
        self.store = ArtifactStore(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def test_new_store_is_empty_and_does_not_create_files_on_read(self):
        self.assertEqual(self.store.list(), [])
        self.assertEqual(
            self.store.verify(),
            {
                "status": "empty",
                "object_count": 0,
                "verified_count": 0,
                "issues": [],
            },
        )
        self.assertFalse(self.root.exists())

    def test_put_get_list_and_verify_round_trip(self):
        artifact = sample_artifact()
        stored = self.store.put(artifact)
        digest = stored["sha256"]

        self.assertTrue(stored["created"])
        self.assertFalse(stored["deduplicated"])
        self.assertEqual(stored["artifact_id"], artifact["artifact_id"])
        self.assertTrue((self.root / "store.json").is_file())
        self.assertTrue((self.root / "objects" / f"{digest}.json").is_file())
        self.assertEqual(self.store.get(digest), artifact)

        entries = self.store.list()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["sha256"], digest)
        self.assertEqual(entries[0]["artifact_type"], "qalc.spectrum")
        self.assertEqual(
            self.store.verify(),
            {
                "status": "valid",
                "object_count": 1,
                "verified_count": 1,
                "issues": [],
            },
        )

    def test_repeated_put_deduplicates_identical_content(self):
        artifact = sample_artifact()
        first = self.store.put(artifact)
        second = self.store.put(copy.deepcopy(artifact))

        self.assertEqual(first["sha256"], second["sha256"])
        self.assertTrue(first["created"])
        self.assertFalse(second["created"])
        self.assertTrue(second["deduplicated"])
        self.assertEqual(len(self.store.list()), 1)
        self.assertEqual(
            len(list((self.root / "objects").glob("*.json"))), 1
        )

    def test_distinct_artifacts_are_stored_under_distinct_hashes(self):
        first = self.store.put(sample_artifact())
        second = self.store.put(
            sample_artifact(
                artifact_id="store-spectrum-02",
                energies=(-0.3, 0.1, 0.4),
            )
        )
        self.assertNotEqual(first["sha256"], second["sha256"])
        self.assertEqual(len(self.store.list()), 2)
        self.assertEqual(self.store.verify()["verified_count"], 2)

    def test_get_rejects_unknown_or_malformed_hash(self):
        with self.assertRaisesRegex(ArtifactStoreError, "64 lowercase hexadecimal"):
            self.store.get("../store.json")
        with self.assertRaisesRegex(ArtifactStoreError, "has not been initialized"):
            self.store.get("a" * 64)

        digest = self.store.put(sample_artifact())["sha256"]
        with self.assertRaisesRegex(ArtifactStoreError, "not indexed"):
            self.store.get("b" * 64)

    def test_invalid_artifact_is_not_written(self):
        bad = sample_artifact()
        bad["scientific_context"]["units"].pop("energy")
        with self.assertRaises(ValueError):
            self.store.put(bad)
        self.assertFalse(self.root.exists())

    def test_corrupt_object_is_rejected_by_get_and_verify(self):
        digest = self.store.put(sample_artifact())["sha256"]
        object_path = self.root / "objects" / f"{digest}.json"
        object_path.write_text("{ this is not JSON", encoding="utf-8")

        with self.assertRaisesRegex(ArtifactStoreError, "could not read artifact object"):
            self.store.get(digest)
        result = self.store.verify()
        self.assertEqual(result["status"], "corrupt")
        self.assertEqual(result["verified_count"], 0)
        self.assertEqual(result["issues"][0]["kind"], "invalid_object")

    def test_object_content_hash_is_checked_even_when_json_remains_valid(self):
        digest = self.store.put(sample_artifact())["sha256"]
        object_path = self.root / "objects" / f"{digest}.json"
        tampered = sample_artifact(energies=(-9.0, 0.0, 9.0))
        object_path.write_text(
            json.dumps(tampered, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ArtifactStoreError, "hash mismatch"):
            self.store.get(digest)

    def test_object_storage_requires_canonical_json_bytes(self):
        digest = self.store.put(sample_artifact())["sha256"]
        object_path = self.root / "objects" / f"{digest}.json"
        normalized = self.store.get(digest)
        object_path.write_text(json.dumps(normalized, indent=2), encoding="utf-8")
        with self.assertRaisesRegex(ArtifactStoreError, "not stored as canonical JSON"):
            self.store.get(digest)
        self.assertEqual(self.store.verify()["status"], "corrupt")

    def test_verify_reports_stale_temporary_and_unexpected_entries(self):
        self.store.put(sample_artifact())
        (self.root / "objects" / ".qalc-tmp-crashed.tmp").write_text(
            "incomplete write", encoding="utf-8"
        )
        (self.root / "objects" / "notes.txt").write_text("not an object", encoding="utf-8")
        result = self.store.verify()
        self.assertEqual(result["status"], "attention_required")
        kinds = {issue["kind"] for issue in result["issues"]}
        self.assertIn("unexpected_object_entry", kinds)

    def test_manifest_metadata_is_checked_against_verified_object(self):
        digest = self.store.put(sample_artifact())["sha256"]
        manifest_path = self.root / "store.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["objects"][0]["artifact_id"] = "forged-id"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        with self.assertRaisesRegex(ArtifactStoreError, "indexed manifest metadata"):
            self.store.get(digest)
        self.assertEqual(self.store.verify()["status"], "corrupt")

    def test_orphan_object_is_reported_without_being_treated_as_indexed(self):
        self.store.put(sample_artifact())
        orphan_digest = "b" * 64
        orphan_path = self.root / "objects" / f"{orphan_digest}.json"
        orphan_path.write_text("{}", encoding="utf-8")

        result = self.store.verify()
        self.assertEqual(result["status"], "attention_required")
        self.assertEqual(result["object_count"], 1)
        self.assertEqual(result["verified_count"], 1)
        self.assertTrue(any(
            issue["kind"] == "orphan_object"
            and issue["sha256"] == orphan_digest
            for issue in result["issues"]
        ))

    def test_cli_put_list_get_and_verify_commands(self):
        artifact = sample_artifact()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.json"
            output_path = root / "retrieved.json"
            store_path = root / "store"
            input_path.write_text(json.dumps(artifact), encoding="utf-8")

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                put_code = qalc_cli.main([
                    "artifact", "put",
                    "--store", str(store_path),
                    "--input", str(input_path),
                ])
            self.assertEqual(put_code, 0)
            put_result = json.loads(output.getvalue())
            digest = put_result["sha256"]

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                list_code = qalc_cli.main([
                    "artifact", "list", "--store", str(store_path),
                ])
            self.assertEqual(list_code, 0)
            listed = json.loads(output.getvalue())
            self.assertEqual(listed["object_count"], 1)
            self.assertEqual(listed["objects"][0]["sha256"], digest)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                get_code = qalc_cli.main([
                    "artifact", "get",
                    "--store", str(store_path),
                    "--sha256", digest,
                    "--output", str(output_path),
                ])
            self.assertEqual(get_code, 0)
            self.assertEqual(
                json.loads(output_path.read_text(encoding="utf-8")),
                artifact,
            )
            self.assertEqual(json.loads(output.getvalue())["status"], "retrieved")

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                verify_code = qalc_cli.main([
                    "artifact", "verify", "--store", str(store_path),
                ])
            self.assertEqual(verify_code, 0)
            self.assertEqual(json.loads(output.getvalue())["status"], "valid")

    def test_cli_get_refuses_export_into_store_directory(self):
        digest = self.store.put(sample_artifact())["sha256"]
        output = io.StringIO()
        errors = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = qalc_cli.main([
                "artifact", "get",
                "--store", str(self.root),
                "--sha256", digest,
                "--output", str(self.root / "export.json"),
            ])
        self.assertEqual(code, 2)
        self.assertIn("outside the artifact store directory", errors.getvalue())

    def test_cli_verify_returns_nonzero_for_store_integrity_issues(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "store"
            store = ArtifactStore(root)
            digest = store.put(sample_artifact())["sha256"]
            (root / "objects" / f"{digest}.json").write_text("broken", encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = qalc_cli.main(["artifact", "verify", "--store", str(root)])
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(output.getvalue())["status"], "corrupt")

    def test_manifest_schema_and_version_are_explicit(self):
        self.store.put(sample_artifact())
        manifest = json.loads((self.root / "store.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], STORE_SCHEMA)
        self.assertEqual(manifest["schema_version"], STORE_SCHEMA_VERSION)
        self.assertEqual(len(manifest["store_id"]), 32)

    def test_missing_index_entry_is_not_implicitly_reconstructed_by_get(self):
        digest = self.store.put(sample_artifact())["sha256"]
        manifest_path = self.root / "store.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["objects"] = []
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ArtifactStoreError, "not indexed"):
            self.store.get(digest)

    def test_cross_process_concurrent_puts_are_serialized_and_deduplicated(self):
        artifact = sample_artifact()
        with ProcessPoolExecutor(
            max_workers=4,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            results = list(executor.map(
                _put_artifact_in_process,
                [str(self.root)] * 8,
                [artifact] * 8,
            ))

        self.assertEqual(len({item["sha256"] for item in results}), 1)
        self.assertEqual(sum(bool(item["created"]) for item in results), 1)
        self.assertEqual(len(self.store.list()), 1)
        self.assertEqual(self.store.verify()["verified_count"], 1)

    def test_same_process_concurrent_puts_are_deduplicated(self):
        from concurrent.futures import ThreadPoolExecutor

        artifact = sample_artifact()
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(lambda _: self.store.put(artifact), range(16)))
        self.assertEqual(len({item["sha256"] for item in results}), 1)
        self.assertEqual(len(self.store.list()), 1)
        self.assertEqual(self.store.verify()["verified_count"], 1)

    def test_store_manifest_schema_matches_python_contract(self):
        schema_path = (
            Path(__file__).resolve().parent
            / "docs" / "schemas" / "qalc-artifact-store-v1.schema.json"
        )
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(schema["properties"]["schema"]["const"], STORE_SCHEMA)
        self.assertEqual(
            schema["properties"]["schema_version"]["const"], STORE_SCHEMA_VERSION
        )
        self.assertEqual(
            schema["properties"]["objects"]["items"]["properties"]["artifact_type"]["enum"],
            [
                "qalc.hamiltonian.matrix",
                "qalc.eigensystem",
                "qalc.spectrum",
                "qalc.observable-series",
                "qalc.wavefunction-state",
                "superatom.radial-eigensystem",
                "qalc.validation-report",
            ],
        )

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks are unavailable")
    def test_store_refuses_a_symlink_root(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "target"
            target.mkdir()
            link = Path(directory) / "store-link"
            try:
                link.symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not permitted")
            with self.assertRaisesRegex(ArtifactStoreError, "root must not be a symlink"):
                ArtifactStore(link).put(sample_artifact())


if __name__ == "__main__":
    unittest.main()
