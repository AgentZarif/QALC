"""Regression tests for the QALC command-line interface."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import qalc_cli
import numpy as np

from qalc_bundle import load_model_bundle


class QALCCLITests(unittest.TestCase):
    def test_serve_rejects_non_loopback_bind_without_starting_server(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = qalc_cli.main(["serve", "--host", "0.0.0.0"])
        self.assertEqual(code, 2)
        self.assertIn("only 127.0.0.1, localhost, and ::1 are permitted", stderr.getvalue())

    def test_models_command_lists_scoped_models(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = qalc_cli.main(["models"])
        self.assertEqual(code, 0)
        self.assertIn("periodic_chain", output.getvalue())
        self.assertIn("not computed", output.getvalue())

    def test_models_json_is_parseable(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = qalc_cli.main(["models", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(
            {item["name"] for item in payload},
            {"periodic_chain", "mackay_peierls", "surface_texture"},
        )

    def test_run_command_emits_strict_json(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = qalc_cli.main([
                "run",
                "--model", "periodic_chain",
                "--n-sites", "8",
                "--steps", "3",
                "--dt", "0.02",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(output.getvalue())
        self.assertTrue(payload["completed"])
        self.assertEqual(payload["model"], "periodic_chain")
        self.assertEqual(payload["steps_requested"], 3)
        json.dumps(payload, allow_nan=False)

    def test_request_file_and_cli_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            request_path = root / "request.json"
            output_path = root / "nested" / "result.json"
            request_path.write_text(
                json.dumps({"model": "periodic_chain", "n_sites": 8, "steps": 2}),
                encoding="utf-8",
            )
            code = qalc_cli.main([
                "run",
                "--request", str(request_path),
                "--steps", "4",
                "--output", str(output_path),
            ])
            self.assertEqual(code, 0)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["steps_requested"], 4)
            self.assertEqual(payload["model_metadata"]["n_sites"], 8)

    def test_matrix_import_and_inspect_round_trip_retains_overlap_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "matrices.npz"
            bundle = root / "sample.qalc"
            report_path = root / "inspect.json"
            hamiltonian = np.asarray([[1.0, 0.1], [0.1, 2.0]])
            overlap = np.asarray([[1.0, 0.02], [0.02, 1.0]])
            np.savez(source, H=hamiltonian, S=overlap)
            metadata_path = root / "metadata.json"
            metadata_path.write_text(
                json.dumps({"energy_unit": "eV", "basis_order": ["a", "b"]}),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--input", str(source),
                    "--params", '{"field": 0.25}',
                    "--metadata", str(metadata_path),
                    "--output", str(bundle),
                ])
            self.assertEqual(code, 0)
            loaded = load_model_bundle(bundle)
            self.assertTrue(loaded.hamiltonian.generalized)
            self.assertEqual(loaded.metadata["parameters"]["field"], 0.25)
            with contextlib.redirect_stdout(io.StringIO()):
                code = qalc_cli.main([
                    "inspect", str(bundle), "--output", str(report_path)
                ])
            self.assertEqual(code, 0)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["dimension"], 2)
            self.assertTrue(report["generalized_eigenproblem"])
            self.assertEqual(report["metadata"]["provider"], "NumPy NPZ")
            self.assertEqual(report["status"], "valid")

    def test_matrix_market_import_preserves_complex_h_and_overlap(self) -> None:
        from scipy import io as scipy_io
        from scipy import sparse as scipy_sparse

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            h_path = root / "hamiltonian.mtx"
            s_path = root / "overlap.mtx"
            bundle_path = root / "matrix-market.qalc"
            h_dense = np.asarray(
                [[1.5, 0.2 + 0.3j], [0.2 - 0.3j, 2.5]],
                dtype=np.complex128,
            )
            s_dense = np.asarray(
                [[1.0, 0.01 + 0.02j], [0.01 - 0.02j, 1.05]],
                dtype=np.complex128,
            )
            scipy_io.mmwrite(h_path, scipy_sparse.coo_matrix(h_dense))
            scipy_io.mmwrite(s_path, scipy_sparse.coo_matrix(s_dense))
            with contextlib.redirect_stdout(io.StringIO()):
                code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--matrix-format", "matrix_market",
                    "--input", str(h_path), "--overlap-input", str(s_path),
                    "--output", str(bundle_path),
                ])
            self.assertEqual(code, 0)
            imported = load_model_bundle(bundle_path)

        self.assertEqual(imported.metadata["provider"], "Matrix Market")
        self.assertTrue(imported.hamiltonian.generalized)
        np.testing.assert_allclose(
            imported.hamiltonian.assemble(format="dense"), h_dense, atol=0.0
        )
        np.testing.assert_allclose(
            imported.hamiltonian.overlap.toarray(), s_dense, atol=0.0
        )
        result = imported.hamiltonian.eigenpairs(k=2)
        self.assertLess(float(np.max(result.residuals)), 1e-12)

    def test_matrix_market_integer_duplicate_coordinates_do_not_wrap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "duplicate-integer.mtx"
            source_text = (
                "%%MatrixMarket matrix coordinate integer general\n"
                "2 2 3\n"
                "1 1 9223372036854775807\n"
                "1 1 1\n"
                "2 2 1\n"
            )
            source.write_text(source_text, encoding="ascii")
            matrix = qalc_cli._load_matrix_market_file(
                source,
                max_file_bytes=4096,
            )
            self.assertEqual(source.read_text(encoding="ascii"), source_text)

        # The duplicate sum is 2**63. Coalescing in int64 would wrap it to
        # -2**63 before QALC's complex128 conversion.
        self.assertEqual(matrix.dtype, np.dtype(np.complex128))
        self.assertEqual(matrix[0, 0], complex(2**63))
        self.assertGreater(matrix[0, 0].real, 0.0)
        self.assertEqual(matrix[1, 1], 1.0 + 0.0j)

    def test_matrix_market_import_rejects_array_format_before_loading(self) -> None:
        from scipy import io as scipy_io

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "array.mtx"
            output = root / "rejected.qalc"
            scipy_io.mmwrite(source, np.asarray([[1.0, 0.2], [0.2, 2.0]]))
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--matrix-format", "matrix_market",
                    "--input", str(source), "--output", str(output),
                ])
            self.assertEqual(code, 2)
            self.assertIn("coordinate format", errors.getvalue())
            self.assertFalse(output.exists())

    def test_matrix_market_import_rejects_file_over_size_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "large.mtx"
            output = root / "rejected.qalc"
            source.write_text(
                "%%MatrixMarket matrix coordinate real general\n" + "%" * 512,
                encoding="ascii",
            )
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--matrix-format", "matrix_market",
                    "--input", str(source), "--max-uncompressed-bytes", "128",
                    "--output", str(output),
                ])
            self.assertEqual(code, 2)
            self.assertIn("exceeding", errors.getvalue())
            self.assertFalse(output.exists())

    def test_sparse_matrix_import_preserves_csr_h_and_csc_overlap(self) -> None:
        from scipy import sparse as scipy_sparse

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            h_path = root / "hamiltonian.npz"
            s_path = root / "overlap.npz"
            bundle_path = root / "sparse-generalized.qalc"
            h_dense = np.asarray([[2.0, 0.2], [0.2, 3.0]], dtype=np.float64)
            s_dense = np.asarray([[1.0, 0.03], [0.03, 1.1]], dtype=np.float64)
            scipy_sparse.save_npz(h_path, scipy_sparse.csr_matrix(h_dense))
            scipy_sparse.save_npz(s_path, scipy_sparse.csc_matrix(s_dense))
            with contextlib.redirect_stdout(io.StringIO()):
                code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--matrix-format", "scipy_sparse_npz",
                    "--input", str(h_path), "--overlap-input", str(s_path),
                    "--output", str(bundle_path),
                ])
            self.assertEqual(code, 0)
            imported = load_model_bundle(bundle_path)

        self.assertEqual(imported.metadata["provider"], "SciPy sparse NPZ")
        self.assertTrue(imported.hamiltonian.generalized)
        np.testing.assert_allclose(
            imported.hamiltonian.assemble(format="dense"), h_dense, atol=0.0
        )
        np.testing.assert_allclose(
            imported.hamiltonian.overlap.toarray(), s_dense, atol=0.0
        )
        result = imported.hamiltonian.eigenpairs(k=2)
        self.assertLess(float(np.max(result.residuals)), 1e-12)

    def test_sparse_matrix_import_rejects_out_of_bounds_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "bad-index.npz"
            output = root / "rejected.qalc"
            np.savez_compressed(
                source,
                format=np.asarray("csr"),
                shape=np.asarray([3, 3], dtype=np.int64),
                data=np.asarray([1.0], dtype=np.float64),
                indices=np.asarray([3], dtype=np.int32),
                indptr=np.asarray([0, 1, 1, 1], dtype=np.int32),
            )
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--matrix-format", "scipy_sparse_npz",
                    "--input", str(source), "--output", str(output),
                ])
            self.assertEqual(code, 2)
            self.assertIn("index outside matrix bounds", errors.getvalue())
            self.assertFalse(output.exists())

    def test_sparse_matrix_import_without_overlap_is_orthonormal(self) -> None:
        from scipy import sparse as scipy_sparse

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "hamiltonian.npz"
            bundle_path = root / "sparse.qalc"
            h_dense = np.asarray([[1.0, -0.15], [-0.15, 2.0]], dtype=np.float64)
            scipy_sparse.save_npz(source, scipy_sparse.csr_matrix(h_dense))
            with contextlib.redirect_stdout(io.StringIO()):
                code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--matrix-format", "scipy_sparse_npz",
                    "--input", str(source), "--output", str(bundle_path),
                ])
            self.assertEqual(code, 0)
            imported = load_model_bundle(bundle_path)
        self.assertEqual(imported.metadata["provider"], "SciPy sparse NPZ")
        self.assertFalse(imported.hamiltonian.generalized)
        np.testing.assert_allclose(
            imported.hamiltonian.assemble(format="dense"), h_dense, atol=0.0
        )

    def test_sparse_matrix_import_rejects_unexpected_members_before_loading(self) -> None:
        from scipy import sparse as scipy_sparse

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "unexpected-sparse.npz"
            output = root / "rejected.qalc"
            scipy_sparse.save_npz(source, scipy_sparse.eye(4, format="csr"))
            with zipfile.ZipFile(source, mode="a") as archive:
                archive.writestr("unexpected.npy", b"not a NumPy array")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--matrix-format", "scipy_sparse_npz",
                    "--input", str(source), "--output", str(output),
                ])
            self.assertEqual(code, 2)
            self.assertIn("not a canonical sparse NPZ matrix", errors.getvalue())
            self.assertFalse(output.exists())

    def test_sparse_matrix_import_rejects_expanded_archive_over_size_limit(self) -> None:
        from scipy import sparse as scipy_sparse

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "large-sparse.npz"
            output = root / "too-large.qalc"
            scipy_sparse.save_npz(
                source,
                scipy_sparse.eye(64, format="csr", dtype=np.float64),
            )
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--matrix-format", "scipy_sparse_npz",
                    "--input", str(source), "--max-uncompressed-bytes", "128",
                    "--output", str(output),
                ])
            self.assertEqual(code, 2)
            self.assertIn("exceeding", errors.getvalue())
            self.assertFalse(output.exists())

    def test_matrix_import_rejects_expanded_npz_over_size_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "large.npz"
            output = root / "too-large.qalc"
            np.savez(source, H=np.eye(16))
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--input", str(source),
                    "--max-uncompressed-bytes", "256",
                    "--output", str(output),
                ])
            self.assertEqual(code, 2)
            self.assertIn("exceeding", errors.getvalue())
            self.assertFalse(output.exists())

    def test_matrix_import_rejects_unexpected_npz_members_before_loading(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "unexpected.npz"
            output = root / "unexpected.qalc"
            np.savez(source, H=np.eye(2))
            with zipfile.ZipFile(source, mode="a") as archive:
                archive.writestr("extra.npy", b"not a NumPy array")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--input", str(source),
                    "--output", str(output),
                ])
            self.assertEqual(code, 2)
            self.assertIn("H.npy and optional S.npy only", errors.getvalue())
            self.assertFalse(output.exists())

    def test_numpy_matrix_example_creates_files_that_cli_can_import(self) -> None:
        example = Path(__file__).resolve().parent / "examples" / "numpy_matrix_cli_quickstart.py"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            completed = subprocess.run(
                [sys.executable, str(example)],
                cwd=root,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            source = root / "external-model.npz"
            metadata = root / "model-metadata.json"
            bundle = root / "external-model.qalc"
            self.assertTrue(source.is_file())
            self.assertTrue(metadata.is_file())
            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = qalc_cli.main([
                    "import",
                    "--provider", "matrix",
                    "--input", str(source),
                    "--metadata", str(metadata),
                    "--output", str(bundle),
                ])
            self.assertEqual(exit_code, 0)
            imported = load_model_bundle(bundle)
            self.assertTrue(imported.hamiltonian.generalized)
            self.assertEqual(imported.metadata["energy_unit"], "eV")
            self.assertEqual(imported.metadata["basis_order"], ["orbital-0", "orbital-1"])
            self.assertEqual(imported.metadata["parameters"]["coupling"], 0.15)


    def test_wannier90_cli_rejects_wsvec_file_over_byte_limit(self) -> None:
        hr_text = """Created by CLI WSVEC byte limit test
1
1
1
0 0 0 1 1 2.0 0.0
"""
        wsvec_text = """## written with use_ws_distance=.true.
0 0 0 1 1
1
0 0 0
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            hr_path = root / "hr.dat"
            wsvec_path = root / "wsvec.dat"
            bundle_path = root / "rejected.qalc"
            hr_path.write_text(hr_text, encoding="utf-8")
            wsvec_path.write_text(wsvec_text, encoding="utf-8")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                code = qalc_cli.main([
                    "import",
                    "--provider", "wannier90",
                    "--input", str(hr_path),
                    "--wsvec", str(wsvec_path),
                    "--max-wsvec-file-bytes", "8",
                    "--k-point", "0,0,0",
                    "--output", str(bundle_path),
                ])
            self.assertEqual(code, 2)
            self.assertIn("max_file_bytes", errors.getvalue())
            self.assertFalse(bundle_path.exists())

    def test_wannier90_cli_rejects_excessive_wsvec_shifts_without_bundle(self) -> None:
        hr_text = """Created by CLI WSVEC limit test
1
1
1
0 0 0 1 1 2.0 0.0
"""
        wsvec_text = """## written with use_ws_distance=.true.
0 0 0 1 1
2
0 0 0
1 0 0
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            hr_path = root / "hr.dat"
            wsvec_path = root / "wsvec.dat"
            bundle_path = root / "rejected.qalc"
            hr_path.write_text(hr_text, encoding="utf-8")
            wsvec_path.write_text(wsvec_text, encoding="utf-8")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                code = qalc_cli.main([
                    "import",
                    "--provider", "wannier90",
                    "--input", str(hr_path),
                    "--wsvec", str(wsvec_path),
                    "--max-wsvec-shifts", "1",
                    "--k-point", "0,0,0",
                    "--output", str(bundle_path),
                ])
            self.assertEqual(code, 2)
            self.assertIn("max_total_shifts", errors.getvalue())
            self.assertFalse(bundle_path.exists())

    def test_wannier90_cli_import_accepts_wsvec_and_saves_provenance(self) -> None:
        hr_text = """Created by CLI WSVEC test
2
1
1
0 0 0 1 1 1.0 0.0
0 0 0 1 2 0.5 0.0
0 0 0 2 1 0.5 0.0
0 0 0 2 2 2.0 0.0
"""
        wsvec_text = """## written with use_ws_distance=.true.
0 0 0 1 1
1
0 0 0
0 0 0 1 2
2
0 0 0
1 0 0
0 0 0 2 1
2
0 0 0
-1 0 0
0 0 0 2 2
1
0 0 0
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            hr_path = root / "seed_hr.dat"
            wsvec_path = root / "seed_wsvec.dat"
            bundle_path = root / "wsvec.qalc"
            hr_path.write_text(hr_text, encoding="utf-8")
            wsvec_path.write_text(wsvec_text, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                code = qalc_cli.main([
                    "import",
                    "--provider", "wannier90",
                    "--input", str(hr_path),
                    "--wsvec", str(wsvec_path),
                    "--k-point", "0.25,0,0",
                    "--output", str(bundle_path),
                ])
            self.assertEqual(code, 0)
            imported = load_model_bundle(bundle_path)
        self.assertTrue(imported.metadata["wsvec_file_used"])
        self.assertTrue(imported.metadata["ws_distance_enabled"])
        self.assertIn("number_of_WS_shifts", imported.metadata["bloch_convention"])
        np.testing.assert_allclose(
            imported.hamiltonian.assemble(format="dense"),
            np.asarray(
                [[1.0, 0.25 + 0.25j], [0.25 - 0.25j, 2.0]],
                dtype=np.complex128,
            ),
            atol=1e-14,
        )

    def test_wannier90_python_quickstart_accepts_wsvec(self) -> None:
        example = Path(__file__).resolve().parent / "examples" / "wannier90_import_quickstart.py"
        hr_text = """Created by WSVEC example test
2
1
1
0 0 0 1 1 1.0 0.0
0 0 0 1 2 0.5 0.0
0 0 0 2 1 0.5 0.0
0 0 0 2 2 2.0 0.0
"""
        wsvec_text = """## written with use_ws_distance=.true.
0 0 0 1 1
1
0 0 0
0 0 0 1 2
2
0 0 0
1 0 0
0 0 0 2 1
2
0 0 0
-1 0 0
0 0 0 2 2
1
0 0 0
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            hr_path = root / "seed_hr.dat"
            wsvec_path = root / "seed_wsvec.dat"
            hr_path.write_text(hr_text, encoding="utf-8")
            wsvec_path.write_text(wsvec_text, encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable, str(example), str(hr_path),
                    "0.25", "0", "0", "--wsvec", str(wsvec_path),
                ],
                cwd=root,
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertTrue(report["metadata"]["wsvec_file_used"])
        self.assertTrue(report["metadata"]["ws_distance_enabled"])
        np.testing.assert_allclose(
            report["eigenvalues_eV"],
            np.linalg.eigvalsh(np.asarray([[1.0, 0.25 + 0.25j], [0.25 - 0.25j, 2.0]])).tolist(),
            atol=1e-14,
        )

    def test_wannier90_tb_python_quickstart_executes_with_wsvec(self) -> None:
        example = Path(__file__).resolve().parent / "examples" / "wannier90_tb_import_quickstart.py"
        tb_text = """written on 07Dec2026 at 12:00:00
2.0 0.0 0.0
0.0 3.0 0.0
0.0 0.0 4.0
2
1
1
0 0 0
1 1 1.0 0.0
1 2 0.25 -0.1
2 1 0.25 0.1
2 2 2.0 0.0
0 0 0
1 1 0.1 0.0 0.2 0.0 0.3 0.0
1 2 0.01 0.02 0.03 0.04 0.05 0.06
2 1 0.01 -0.02 0.03 -0.04 0.05 -0.06
2 2 0.4 0.0 0.5 0.0 0.6 0.0
"""
        wsvec_text = """## written with use_ws_distance=.true.
0 0 0 1 1
1
0 0 0
0 0 0 1 2
2
0 0 0
1 0 0
0 0 0 2 1
2
0 0 0
-1 0 0
0 0 0 2 2
1
0 0 0
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tb_path = root / "model_tb.dat"
            wsvec_path = root / "model_wsvec.dat"
            bundle_path = root / "model.qalc"
            tb_path.write_text(tb_text, encoding="utf-8")
            wsvec_path.write_text(wsvec_text, encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable, str(example), str(tb_path), "0.25", "0", "0",
                    "--wsvec", str(wsvec_path), "--output", str(bundle_path),
                ],
                cwd=root,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(completed.stdout)
            loaded = load_model_bundle(bundle_path)
        self.assertEqual(report["status"], "imported")
        self.assertIn("position_operator_real_space_angstrom", report["auxiliary_arrays"])
        self.assertTrue(loaded.metadata["wsvec_file_used"])
        self.assertIn("position_operator_wsvec_shifts", loaded.auxiliary_arrays)

    def test_wannier90_tb_cli_accepts_wsvec_and_preserves_provenance(self) -> None:
        tb_text = """written on 07Dec2026 at 12:00:00
2.0 0.0 0.0
0.0 3.0 0.0
0.0 0.0 4.0
2
1
1
0 0 0
1 1 1.0 0.0
1 2 0.25 -0.1
2 1 0.25 0.1
2 2 2.0 0.0
0 0 0
1 1 0.1 0.0 0.2 0.0 0.3 0.0
1 2 0.01 0.02 0.03 0.04 0.05 0.06
2 1 0.01 -0.02 0.03 -0.04 0.05 -0.06
2 2 0.4 0.0 0.5 0.0 0.6 0.0
"""
        wsvec_text = """## written with use_ws_distance=.true.
0 0 0 1 1
1
0 0 0
0 0 0 1 2
2
0 0 0
1 0 0
0 0 0 2 1
2
0 0 0
-1 0 0
0 0 0 2 2
1
0 0 0
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "model_tb.dat"
            wsvec = root / "model_wsvec.dat"
            bundle = root / "model.qalc"
            source.write_text(tb_text, encoding="utf-8")
            wsvec.write_text(wsvec_text, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                code = qalc_cli.main([
                    "import", "--provider", "wannier90_tb",
                    "--input", str(source), "--wsvec", str(wsvec),
                    "--k-point", "0.25,0,0", "--output", str(bundle),
                ])
            self.assertEqual(code, 0)
            loaded = load_model_bundle(bundle)
        self.assertTrue(loaded.metadata["wsvec_file_supplied"])
        self.assertTrue(loaded.metadata["wsvec_file_used"])
        self.assertEqual(loaded.metadata["source_format"], "seedname_tb.dat")
        self.assertIn("position_operator_real_space_angstrom", loaded.auxiliary_arrays)
        self.assertIn("position_operator_wsvec_shifts", loaded.auxiliary_arrays)
        self.assertIn("position_operator_wsvec_shift_counts", loaded.auxiliary_arrays)
        self.assertTrue(
            np.all(loaded.auxiliary_arrays["position_operator_wsvec_shift_counts"] >= 1)
        )

    def test_wannier90_tb_cli_import_round_trips_geometry_and_position_arrays(self) -> None:
        tb_text = """written on 07Dec2026 at 12:00:00
2.0 0.0 0.0
0.0 3.0 0.0
0.0 0.0 4.0
2
1
1
0 0 0
1 1 1.0 0.0
1 2 0.25 -0.1
2 1 0.25 0.1
2 2 2.0 0.0
0 0 0
1 1 0.1 0.0 0.2 0.0 0.3 0.0
1 2 0.01 0.02 0.03 0.04 0.05 0.06
2 1 0.01 -0.02 0.03 -0.04 0.05 -0.06
2 2 0.4 0.0 0.5 0.0 0.6 0.0
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "model_tb.dat"
            bundle = root / "model.qalc"
            report_path = root / "inspect.json"
            source.write_text(tb_text, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                code = qalc_cli.main([
                    "import", "--provider", "wannier90_tb",
                    "--input", str(source),
                    "--k-point", "0,0,0",
                    "--output", str(bundle),
                ])
            self.assertEqual(code, 0)
            loaded = load_model_bundle(bundle)
            with contextlib.redirect_stdout(io.StringIO()):
                inspect_code = qalc_cli.main([
                    "inspect", str(bundle), "--output", str(report_path),
                ])
            self.assertEqual(inspect_code, 0)
            report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded.metadata["source_format"], "seedname_tb.dat")
        np.testing.assert_allclose(
            loaded.metadata["lattice_vectors_cartesian_angstrom"],
            np.diag([2.0, 3.0, 4.0]),
        )
        self.assertEqual(
            set(loaded.auxiliary_arrays),
            {
                "position_operator_real_space_angstrom",
                "position_operator_r_vectors",
                "wannier90_hr_r_vectors",
                "wannier90_hr_degeneracies",
                "wannier90_hr_hopping_matrices",
            },
        )
        np.testing.assert_allclose(
            loaded.auxiliary_arrays["position_operator_real_space_angstrom"][0, 0],
            np.asarray([[0.1, 0.01 + 0.02j], [0.01 - 0.02j, 0.4]]),
        )
        self.assertIn("position_operator_real_space_angstrom", report["auxiliary_arrays"])

    def test_evaluate_wannier90_hr_bundle_at_new_k_point(self) -> None:
        # H(k) = 0.2 - 2 cos(2 pi k_x), so k_x = 0.25 gives E = 0.2.
        hr_text = """Created by QALC evaluate test
1
3
1 1 1
-1 0 0 1 1 -1.0 0.0
0 0 0 1 1 0.2 0.0
1 0 0 1 1 -1.0 0.0
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "seed_hr.dat"
            bundle = root / "wannier.qalc"
            source.write_text(hr_text, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                import_code = qalc_cli.main([
                    "import", "--provider", "wannier90",
                    "--input", str(source), "--k-point", "0,0,0",
                    "--output", str(bundle),
                ])
            self.assertEqual(import_code, 0)
            imported = load_model_bundle(bundle)
            self.assertEqual(imported.metadata["source_model_snapshot"]["status"], "serialized")
            self.assertIn("wannier90_hr_hopping_matrices", imported.auxiliary_arrays)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                evaluate_code = qalc_cli.main([
                    "evaluate", str(bundle),
                    "--k-point", "0.25,0,0",
                    "--eigenpairs", "1",
                ])
            self.assertEqual(evaluate_code, 0)
            report = json.loads(output.getvalue())

        self.assertEqual(report["evaluation_mode"], "reconstructed_source_model_at_k_point")
        self.assertEqual(report["k_point_reduced"], [0.25, 0.0, 0.0])
        self.assertAlmostEqual(report["eigensolver"]["eigenvalues"][0], 0.2, places=12)
        self.assertLess(report["eigensolver"]["residuals"][0], 1e-12)

    def test_evaluate_stored_generalized_matrix_without_k_point(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "matrices.npz"
            bundle = root / "generalized.qalc"
            np.savez(
                source,
                H=np.asarray([[2.0, 0.0], [0.0, 6.0]]),
                S=np.asarray([[1.0, 0.0], [0.0, 2.0]]),
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    qalc_cli.main([
                        "import", "--provider", "matrix",
                        "--input", str(source), "--output", str(bundle),
                    ]),
                    0,
                )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                evaluate_code = qalc_cli.main([
                    "evaluate", str(bundle), "--eigenpairs", "2",
                ])
            self.assertEqual(evaluate_code, 0)
            report = json.loads(output.getvalue())

        self.assertEqual(report["evaluation_mode"], "stored_import_matrix")
        self.assertTrue(report["generalized_eigenproblem"])
        np.testing.assert_allclose(
            report["eigensolver"]["eigenvalues"], [2.0, 3.0], atol=1e-12
        )

    def test_evaluate_rejects_k_point_for_finite_provider(self) -> None:
        factory_source = """import numpy as np
from scipy import sparse
class FinalizedModel:
    def hamiltonian_submatrix(self, **kwargs):
        matrix = sparse.csr_matrix(np.eye(2))
        orbitals = np.asarray([1, 1], dtype=np.int64)
        return matrix, orbitals, orbitals.copy()
def build_model():
    return FinalizedModel()
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factory = root / "kwant_factory.py"
            bundle = root / "finite.qalc"
            factory.write_text(factory_source, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    qalc_cli.main([
                        "import", "--provider", "kwant",
                        "--factory", f"{factory}:build_model",
                        "--output", str(bundle),
                    ]),
                    0,
                )
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                code = qalc_cli.main([
                    "evaluate", str(bundle), "--k-point", "0.1,0,0"
                ])
        self.assertEqual(code, 2)
        self.assertIn(
            "supported only for reconstructable Wannier90",
            errors.getvalue(),
        )

    def test_evaluate_rejects_invalid_eigenpair_count(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "matrix.npz"
            bundle = root / "matrix.qalc"
            np.savez(source, H=np.eye(2))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    qalc_cli.main([
                        "import", "--provider", "matrix",
                        "--input", str(source), "--output", str(bundle),
                    ]),
                    0,
                )
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                code = qalc_cli.main([
                    "evaluate", str(bundle), "--eigenpairs", "3"
                ])
        self.assertEqual(code, 2)
        self.assertIn(
            "--eigenpairs must be an integer between 1 and 2",
            errors.getvalue(),
        )

    def test_wannier90_import_saves_one_validated_bloch_matrix(self) -> None:
        hr_text = """Created by CLI test
1
1
1
0 0 0 1 1 2.0 0.0
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "seed_hr.dat"
            bundle = root / "wannier.qalc"
            source.write_text(hr_text, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                code = qalc_cli.main([
                    "import", "--provider", "wannier90",
                    "--input", str(source),
                    "--k-point", "0,0,0",
                    "--output", str(bundle),
                ])
            self.assertEqual(code, 0)
            imported = load_model_bundle(bundle)
            self.assertEqual(imported.metadata["provider"], "Wannier90")
            self.assertEqual(imported.hamiltonian.dimension, 1)
            self.assertAlmostEqual(
                imported.hamiltonian.eigenpairs(k=1).eigenvalues[0],
                2.0,
            )

    def test_factory_import_loads_a_trusted_finite_model_builder(self) -> None:
        factory_source = """import numpy as np
from scipy import sparse

class FinalizedModel:
    def hamiltonian_submatrix(self, **kwargs):
        matrix = sparse.csr_matrix(np.asarray([[1.0, -0.5], [-0.5, 1.0]]))
        orbitals = np.asarray([1, 1], dtype=np.int64)
        return matrix, orbitals, orbitals.copy()

def build_model():
    return FinalizedModel()
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factory = root / "model_factory.py"
            bundle = root / "kwant.qalc"
            factory.write_text(factory_source, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                code = qalc_cli.main([
                    "import", "--provider", "kwant",
                    "--factory", f"{factory}:build_model",
                    "--params", '{"gate": 0.1}',
                    "--output", str(bundle),
                ])
            self.assertEqual(code, 0)
            imported = load_model_bundle(bundle)
            self.assertEqual(imported.metadata["provider"], "Kwant")
            self.assertEqual(imported.metadata["orbitals_per_site"], [1, 1])
            self.assertEqual(imported.metadata["parameters"], {"gate": 0.1})

    def test_inspect_rejects_invalid_bundle_with_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.qalc"
            path.write_bytes(b"not a zip archive")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                code = qalc_cli.main(["inspect", str(path)])
            self.assertEqual(code, 2)
            self.assertIn("QALC inspection error", errors.getvalue())

    def test_export_dense_npz_round_trip_preserves_h_s_and_metadata_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.npz"
            bundle = root / "source.qalc"
            exported = root / "exported.npz"
            metadata = root / "exported-metadata.json"
            round_trip = root / "round-trip.qalc"
            h_dense = np.asarray(
                [[1.5, 0.2 + 0.3j], [0.2 - 0.3j, 2.5]],
                dtype=np.complex128,
            )
            s_dense = np.asarray(
                [[1.0, 0.01 + 0.02j], [0.01 - 0.02j, 1.05]],
                dtype=np.complex128,
            )
            np.savez(source, H=h_dense, S=s_dense)
            with contextlib.redirect_stdout(io.StringIO()):
                import_code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--input", str(source), "--output", str(bundle),
                ])
                export_code = qalc_cli.main([
                    "export", str(bundle), "--matrix-format", "dense_npz",
                    "--output", str(exported), "--metadata-output", str(metadata),
                ])
            self.assertEqual(import_code, 0)
            self.assertEqual(export_code, 0)
            with np.load(exported, allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["H"], h_dense)
                np.testing.assert_array_equal(arrays["S"], s_dense)
            sidecar = json.loads(metadata.read_text(encoding="utf-8"))
            self.assertEqual(
                sidecar["qalc_export"]["source_bundle_metadata"]["provider"],
                "NumPy NPZ",
            )
            self.assertEqual(
                sidecar["qalc_export"]["source_auxiliary_arrays_not_exported"],
                {},
            )
            with contextlib.redirect_stdout(io.StringIO()):
                round_trip_code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--input", str(exported), "--metadata", str(metadata),
                    "--output", str(round_trip),
                ])
            self.assertEqual(round_trip_code, 0)
            imported = load_model_bundle(round_trip)
            np.testing.assert_array_equal(
                imported.hamiltonian.assemble(format="dense"), h_dense
            )
            np.testing.assert_array_equal(
                imported.hamiltonian.overlap.toarray(), s_dense
            )
            self.assertEqual(
                imported.metadata["qalc_export"]["source_bundle_metadata"]["provider"],
                "NumPy NPZ",
            )

    def test_export_sparse_npz_and_matrix_market_preserve_complex_h_and_s(self) -> None:
        from scipy import io as scipy_io
        from scipy import sparse as scipy_sparse

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.npz"
            bundle = root / "source.qalc"
            h_dense = np.asarray(
                [
                    [2.0, 0.2 + 0.1j, 0.0],
                    [0.2 - 0.1j, 3.0, -0.1 + 0.05j],
                    [0.0, -0.1 - 0.05j, 4.0],
                ],
                dtype=np.complex128,
            )
            s_dense = np.asarray(
                [
                    [1.0, 0.03 + 0.01j, 0.0],
                    [0.03 - 0.01j, 1.1, 0.02 - 0.005j],
                    [0.0, 0.02 + 0.005j, 1.2],
                ],
                dtype=np.complex128,
            )
            np.savez(source, H=h_dense, S=s_dense)
            with contextlib.redirect_stdout(io.StringIO()):
                import_code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--input", str(source), "--output", str(bundle),
                ])
            self.assertEqual(import_code, 0)

            for matrix_format, suffix in (
                ("scipy_sparse_npz", ".npz"),
                ("matrix_market", ".mtx"),
            ):
                with self.subTest(matrix_format=matrix_format):
                    h_path = root / f"{matrix_format}-H{suffix}"
                    s_path = root / f"{matrix_format}-S{suffix}"
                    with contextlib.redirect_stdout(io.StringIO()):
                        export_code = qalc_cli.main([
                            "export", str(bundle),
                            "--matrix-format", matrix_format,
                            "--output", str(h_path),
                            "--overlap-output", str(s_path),
                        ])
                    self.assertEqual(export_code, 0)
                    self.assertTrue(h_path.is_file())
                    self.assertTrue(s_path.is_file())
                    if matrix_format == "scipy_sparse_npz":
                        loaded_h = scipy_sparse.load_npz(h_path).toarray()
                        loaded_s = scipy_sparse.load_npz(s_path).toarray()
                    else:
                        loaded_h = scipy_sparse.csr_matrix(
                            scipy_io.mmread(h_path)
                        ).toarray()
                        loaded_s = scipy_sparse.csr_matrix(
                            scipy_io.mmread(s_path)
                        ).toarray()
                    np.testing.assert_allclose(
                        loaded_h, h_dense, rtol=0.0, atol=1e-14
                    )
                    np.testing.assert_allclose(
                        loaded_s, s_dense, rtol=0.0, atol=1e-14
                    )

                    # Round-trip the exported files through QALC's own importer,
                    # not just through SciPy's reader.
                    round_trip = root / f"{matrix_format}-round-trip.qalc"
                    with contextlib.redirect_stdout(io.StringIO()):
                        import_code = qalc_cli.main([
                            "import", "--provider", "matrix",
                            "--matrix-format", matrix_format,
                            "--input", str(h_path),
                            "--overlap-input", str(s_path),
                            "--output", str(round_trip),
                        ])
                    self.assertEqual(import_code, 0)
                    reloaded = load_model_bundle(round_trip)
                    np.testing.assert_allclose(
                        reloaded.hamiltonian.assemble(format="dense"),
                        h_dense,
                        rtol=0.0,
                        atol=1e-14,
                    )
                    np.testing.assert_allclose(
                        reloaded.hamiltonian.overlap.toarray(),
                        s_dense,
                        rtol=0.0,
                        atol=1e-14,
                    )
                    source_eigenvalues = np.linalg.eigvals(
                        np.linalg.solve(s_dense, h_dense)
                    )
                    qalc_eigenvalues = reloaded.hamiltonian.eigenpairs(k=3).eigenvalues
                    np.testing.assert_allclose(
                        qalc_eigenvalues,
                        np.sort(source_eigenvalues.real),
                        rtol=0.0,
                        atol=1e-12,
                    )

    def test_sparse_export_import_round_trip_without_overlap(self) -> None:
        from scipy import sparse as scipy_sparse

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.npz"
            bundle = root / "source.qalc"
            exported = root / "H.npz"
            reimported = root / "reimported.qalc"
            h_dense = np.asarray(
                [[2.0, 0.25 - 0.1j], [0.25 + 0.1j, 3.0]],
                dtype=np.complex128,
            )
            np.savez(source, H=h_dense)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    qalc_cli.main([
                        "import", "--provider", "matrix",
                        "--input", str(source), "--output", str(bundle),
                    ]),
                    0,
                )
                self.assertEqual(
                    qalc_cli.main([
                        "export", str(bundle),
                        "--matrix-format", "scipy_sparse_npz",
                        "--output", str(exported),
                    ]),
                    0,
                )
                self.assertEqual(
                    qalc_cli.main([
                        "import", "--provider", "matrix",
                        "--matrix-format", "scipy_sparse_npz",
                        "--input", str(exported), "--output", str(reimported),
                    ]),
                    0,
                )
            imported = load_model_bundle(reimported)
            self.assertFalse(imported.hamiltonian.generalized)
            np.testing.assert_allclose(
                scipy_sparse.load_npz(exported).toarray(),
                h_dense,
                rtol=0.0,
                atol=0.0,
            )
            np.testing.assert_allclose(
                imported.hamiltonian.assemble(format="dense"),
                h_dense,
                rtol=0.0,
                atol=0.0,
            )

    def test_export_refuses_overlap_loss_and_dense_memory_overrun(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.npz"
            bundle = root / "source.qalc"
            sparse_output = root / "sparse-H.npz"
            dense_output = root / "dense.npz"
            np.savez(
                source,
                H=np.asarray([[1.0, 0.1], [0.1, 2.0]]),
                S=np.asarray([[1.0, 0.02], [0.02, 1.0]]),
            )
            with contextlib.redirect_stdout(io.StringIO()):
                import_code = qalc_cli.main([
                    "import", "--provider", "matrix",
                    "--input", str(source), "--output", str(bundle),
                ])
            self.assertEqual(import_code, 0)

            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                missing_overlap_code = qalc_cli.main([
                    "export", str(bundle),
                    "--matrix-format", "scipy_sparse_npz",
                    "--output", str(sparse_output),
                ])
            self.assertEqual(missing_overlap_code, 2)
            self.assertIn("--overlap-output", errors.getvalue())
            self.assertFalse(sparse_output.exists())

            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                dense_code = qalc_cli.main([
                    "export", str(bundle), "--matrix-format", "dense_npz",
                    "--output", str(dense_output), "--max-dense-bytes", "1",
                ])
            self.assertEqual(dense_code, 2)
            self.assertIn("exceeding --max-dense-bytes", errors.getvalue())
            self.assertFalse(dense_output.exists())

    def test_export_rejects_colliding_outputs_and_source_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.npz"
            bundle = root / "source.qalc"
            exported = root / "exported.npz"
            np.savez(source, H=np.eye(2), S=np.eye(2))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    qalc_cli.main([
                        "import", "--provider", "matrix",
                        "--input", str(source), "--output", str(bundle),
                    ]),
                    0,
                )

            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                collision = qalc_cli.main([
                    "export", str(bundle), "--matrix-format", "scipy_sparse_npz",
                    "--output", str(exported), "--overlap-output", str(exported),
                ])
            self.assertEqual(collision, 2)
            self.assertIn("must be different files", errors.getvalue())
            self.assertFalse(exported.exists())

            alias = root / "source-alias.npz"
            try:
                alias.symlink_to(bundle)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"file symlinks are unavailable in this environment: {exc}")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                source_overwrite = qalc_cli.main([
                    "export", str(bundle), "--matrix-format", "dense_npz",
                    "--output", str(alias), "--overwrite",
                ])
            self.assertEqual(source_overwrite, 2)
            self.assertIn("must not overwrite the source", errors.getvalue())

    def test_invalid_request_returns_nonzero_without_json_success(self) -> None:
        output = io.StringIO()
        errors = io.StringIO()
        with tempfile.TemporaryDirectory() as temporary:
            request_path = Path(temporary) / "bad.json"
            request_path.write_text(
                json.dumps({"model": "periodic_chain", "unexpected": True}),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                code = qalc_cli.main(["run", "--request", str(request_path)])
        self.assertEqual(code, 2)
        self.assertEqual(output.getvalue(), "")
        self.assertIn("unexpected", errors.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
