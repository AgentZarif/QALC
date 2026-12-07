"""Regression tests for the QALC command-line interface."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import qalc_cli


class QALCCLITests(unittest.TestCase):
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
