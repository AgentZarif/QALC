"""Command-line interface for QALC's local finite-system simulation service.

Examples
--------
qalc models
qalc run --model periodic_chain --n-sites 16 --steps 100 --dt 0.05
qalc run --request examples/periodic_chain_request.json --output outputs/run.json
qalc serve
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import zipfile

import numpy as np
from pathlib import Path
from typing import Any, Sequence


MODEL_CATALOG: tuple[dict[str, str], ...] = (
    {
        "name": "periodic_chain",
        "description": "1D periodic nearest-neighbour tight-binding chain; 2D topology diagnostics are undefined.",
    },
    {
        "name": "mackay_peierls",
        "description": "Finite 3D Mackay icosahedral graph with orbital Peierls phases; a full 3D bulk invariant is not computed.",
    },
    {
        "name": "surface_texture",
        "description": "Projected outer-surface spin-texture model; reports a surface line-bundle Chern number, not a bulk 3D invariant.",
    },
)


def build_parser() -> argparse.ArgumentParser:
    """Build the public QALC command-line parser."""
    parser = argparse.ArgumentParser(
        prog="qalc",
        description=(
            "Run QALC finite-system quantum-model simulations. "
            "This is a model-Hamiltonian toolkit, not an ab-initio DFT package."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version="QALC 2.0.0",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    models = commands.add_parser("models", help="list the built-in simulation models")
    models.add_argument(
        "--json",
        action="store_true",
        help="print the model catalogue as JSON",
    )

    engines = commands.add_parser("engines", help="list registered physics engines")
    engines.add_argument("--json", action="store_true", help="print engine metadata as JSON")

    engine = commands.add_parser("engine", help="inspect or run a registered physics engine")
    engine_actions = engine.add_subparsers(dest="engine_action", required=True)
    engine_info = engine_actions.add_parser("info", help="show one engine's model scope and operations")
    engine_info.add_argument("engine_id", help="registered engine identifier")
    engine_info.add_argument("--json", action="store_true", help="print engine metadata as JSON")
    engine_run = engine_actions.add_parser("run", help="execute a versioned engine configuration")
    engine_run.add_argument("engine_id", choices=("qalc-core", "superatom-ti", "superatom"), help="engine to execute")
    engine_run.add_argument("--config", type=Path, required=True, help="engine configuration JSON file")
    engine_run.add_argument(
        "--output", type=Path, default=Path("-"),
        help="write the versioned QALC engine result JSON; '-' writes to stdout",
    )

    experiment = commands.add_parser("experiment", help="run a reproducible multi-engine experiment")
    experiment_actions = experiment.add_subparsers(dest="experiment_action", required=True)
    experiment_run = experiment_actions.add_parser("run", help="execute independent engine tasks concurrently")
    experiment_run.add_argument("--config", type=Path, required=True, help="QALC experiment JSON file")
    experiment_run.add_argument(
        "--output", type=Path, default=Path("-"),
        help="write the experiment result JSON; '-' writes to stdout",
    )

    experiment_ingest = experiment_actions.add_parser(
        "ingest-artifacts",
        help="extract supported artifacts from an experiment result into a local store",
    )
    experiment_ingest.add_argument("--input", type=Path, required=True, help="completed qalc.experiment-run-result JSON file")
    experiment_ingest.add_argument("--store", type=Path, required=True, help="local content-addressed artifact store")
    experiment_ingest.add_argument(
        "--output", type=Path, default=Path("-"),
        help="write the ingestion report JSON; '-' writes to stdout",
    )

    workflow = commands.add_parser("workflow", help="run a dependency-aware typed-artifact research workflow")
    workflow_actions = workflow.add_subparsers(dest="workflow_action", required=True)
    workflow_run = workflow_actions.add_parser("run", help="execute a task DAG and pass declared typed artifacts to analysis nodes")
    workflow_run.add_argument("--config", type=Path, required=True, help="qalc.workflow v1 JSON manifest")
    workflow_run.add_argument(
        "--output", type=Path, default=Path("-"),
        help="write the qalc.workflow-run-result JSON; '-' writes to stdout",
    )

    project = commands.add_parser("project", help="manage a portable local QALC research project")
    project_actions = project.add_subparsers(dest="project_action", required=True)

    project_init = project_actions.add_parser("init", help="initialize a local research project")
    project_init.add_argument("--root", type=Path, required=True, help="new project directory")
    project_init.add_argument("--id", required=True, help="stable project identifier")
    project_init.add_argument("--title", required=True, help="human-readable project title")
    project_init.add_argument("--description", default="", help="optional project description")

    project_run = project_actions.add_parser("run", help="run an experiment and preserve it in the project")
    project_run.add_argument("--root", type=Path, required=True, help="existing project directory")
    project_run.add_argument("--config", type=Path, required=True, help="qalc.experiment v1 manifest")

    project_add = project_actions.add_parser("add-experiment", help="ingest a saved experiment result into the project")
    project_add.add_argument("--root", type=Path, required=True, help="existing project directory")
    project_add.add_argument("--input", type=Path, required=True, help="qalc.experiment-run-result JSON")

    project_run_workflow = project_actions.add_parser(
        "run-workflow",
        help="run a dependency-aware DAG and preserve its artifacts in the project",
    )
    project_run_workflow.add_argument("--root", type=Path, required=True, help="existing project directory")
    project_run_workflow.add_argument("--config", type=Path, required=True, help="qalc.workflow v1 JSON manifest")

    project_add_workflow = project_actions.add_parser(
        "add-workflow",
        help="ingest a saved qalc.workflow-run-result into the project",
    )
    project_add_workflow.add_argument("--root", type=Path, required=True, help="existing project directory")
    project_add_workflow.add_argument("--input", type=Path, required=True, help="qalc.workflow-run-result JSON")

    project_list_workflows = project_actions.add_parser(
        "list-workflows",
        help="list preserved dependency-aware workflow runs",
    )
    project_list_workflows.add_argument("--root", type=Path, required=True, help="existing project directory")

    project_run_workflow = project_actions.add_parser(
        "run-workflow",
        help="run a dependency-aware DAG and preserve its artifacts in the project",
    )
    project_run_workflow.add_argument("--root", type=Path, required=True, help="existing project directory")
    project_run_workflow.add_argument("--config", type=Path, required=True, help="qalc.workflow v1 JSON manifest")

    project_add_workflow = project_actions.add_parser(
        "add-workflow",
        help="ingest a saved qalc.workflow-run-result into the project",
    )
    project_add_workflow.add_argument("--root", type=Path, required=True, help="existing project directory")
    project_add_workflow.add_argument("--input", type=Path, required=True, help="qalc.workflow-run-result JSON")

    project_list_workflows = project_actions.add_parser(
        "list-workflows",
        help="list preserved dependency-aware workflow runs",
    )
    project_list_workflows.add_argument("--root", type=Path, required=True, help="existing project directory")

    project_list = project_actions.add_parser("list", help="list the project's preserved experiments")
    project_list.add_argument("--root", type=Path, required=True, help="existing project directory")

    project_verify = project_actions.add_parser("verify", help="verify project records and artifact integrity")
    project_verify.add_argument("--root", type=Path, required=True, help="existing project directory")

    artifact = commands.add_parser("artifact", help="validate and fingerprint a typed scientific artifact")
    artifact_actions = artifact.add_subparsers(dest="artifact_action", required=True)
    artifact_validate = artifact_actions.add_parser("validate", help="validate an artifact against its v1 scientific contract")
    artifact_validate.add_argument("--input", type=Path, required=True, help="scientific artifact JSON file")
    artifact_validate.add_argument(
        "--normalized-output", type=Path,
        help="optionally write the validated normalized artifact JSON to this path",
    )

    artifact_extract = artifact_actions.add_parser(
        "extract-superatom-radial",
        help="extract a typed radial eigensystem from a saved Superatom engine result",
    )
    artifact_extract.add_argument("--input", type=Path, required=True, help="Superatom qalc.engine-run-result JSON file")
    artifact_extract.add_argument("--calculation-id", required=True, help="native fd_eigensystem calculation ID")
    artifact_extract.add_argument("--artifact-id", help="optional stable artifact identifier")
    artifact_extract.add_argument("--output", type=Path, required=True, help="output scientific artifact JSON file")

    core_validation = artifact_actions.add_parser(
        "extract-qalc-core-validation",
        help="extract a scoped numerical validation report from a QALC Core run",
    )
    core_validation.add_argument("--input", type=Path, required=True, help="QALC Core qalc.engine-run-result JSON file")
    core_validation.add_argument("--artifact-id", help="optional stable artifact identifier")
    core_validation.add_argument("--output", type=Path, required=True, help="output validation artifact JSON file")

    core_wavefunction = artifact_actions.add_parser(
        "extract-qalc-core-wavefunction",
        help="extract the final periodic-chain wavefunction from a QALC Core run",
    )
    core_wavefunction.add_argument("--input", type=Path, required=True, help="QALC Core qalc.engine-run-result JSON file")
    core_wavefunction.add_argument("--artifact-id", help="optional stable artifact identifier")
    core_wavefunction.add_argument("--output", type=Path, required=True, help="output wavefunction artifact JSON file")

    core_hamiltonian = artifact_actions.add_parser(
        "extract-qalc-core-hamiltonian",
        help="reconstruct a periodic-chain Hamiltonian from a QALC Core run's verified input",
    )
    core_hamiltonian.add_argument("--input", type=Path, required=True, help="QALC Core qalc.engine-run-result JSON file")
    core_hamiltonian.add_argument("--artifact-id", help="optional stable artifact identifier")
    core_hamiltonian.add_argument("--output", type=Path, required=True, help="output Hamiltonian artifact JSON file")

    artifact_diagonalize = artifact_actions.add_parser(
        "diagonalize",
        help="diagonalize a validated Hermitian Hamiltonian artifact",
    )
    artifact_diagonalize.add_argument("--input", type=Path, required=True, help="Hamiltonian scientific-artifact JSON file")
    artifact_diagonalize.add_argument("--spectrum-output", type=Path, required=True, help="output spectrum artifact JSON file")
    artifact_diagonalize.add_argument("--eigensystem-output", type=Path, required=True, help="output eigensystem artifact JSON file")
    artifact_diagonalize.add_argument("--tolerance", type=float, default=1e-10, help="maximum relative eigenpair/orthogonality residual (default: 1e-10)")

    artifact_put = artifact_actions.add_parser("put", help="store a validated artifact by content hash")
    artifact_put.add_argument("--store", type=Path, required=True, help="local artifact-store directory")
    artifact_put.add_argument("--input", type=Path, required=True, help="scientific artifact JSON file")

    artifact_get = artifact_actions.add_parser("get", help="retrieve and verify one stored artifact")
    artifact_get.add_argument("--store", type=Path, required=True, help="local artifact-store directory")
    artifact_get.add_argument("--sha256", required=True, help="64-character content SHA-256")
    artifact_get.add_argument("--output", type=Path, required=True, help="destination artifact JSON file")

    artifact_list = artifact_actions.add_parser("list", help="list indexed artifacts without loading payloads")
    artifact_list.add_argument("--store", type=Path, required=True, help="local artifact-store directory")

    artifact_verify = artifact_actions.add_parser("verify", help="verify the complete local artifact store")
    artifact_verify.add_argument("--store", type=Path, required=True, help="local artifact-store directory")

    run = commands.add_parser("run", help="run a finite-system simulation")
    run.add_argument(
        "--request",
        type=Path,
        help="JSON request file; explicit command-line options override values in the file",
    )
    run.add_argument("--model", choices=tuple(item["name"] for item in MODEL_CATALOG))
    run.add_argument("--steps", type=int, help="number of propagation steps (1–10000)")
    run.add_argument("--dt", type=float, help="time step in eV^-1 (0, 1]")
    run.add_argument("--n-sites", type=int, dest="n_sites", help="site count for periodic_chain (4–256)")
    run.add_argument("--hopping", type=float, dest="hopping_eV", help="nearest-neighbour hopping in eV")
    run.add_argument("--onsite", type=float, dest="onsite_eV", help="onsite energy in eV")
    run.add_argument("--lattice-spacing", type=float, dest="lattice_spacing")
    run.add_argument("--order", type=int, help="Mackay shell order (1–3)")
    run.add_argument("--flux-density", type=float, dest="flux_density")
    run.add_argument("--mass-offset", type=float, dest="mass_offset")
    run.add_argument("--exchange", type=float, dest="exchange_eV", help="surface exchange energy in eV")
    run.add_argument("--norm-tolerance", type=float, dest="norm_tolerance")
    run.add_argument(
        "--energy-tolerance",
        type=float,
        dest="relative_energy_tolerance",
        help="relative energy-drift sentinel tolerance",
    )
    run.add_argument(
        "--output",
        type=Path,
        default=Path("-"),
        help="write strict JSON to this path; '-' writes to stdout (default)",
    )

    imported = commands.add_parser(
        "import",
        help="import an external Hamiltonian and save a .qalc bundle",
    )
    imported.add_argument(
        "--provider",
        choices=("wannier90", "wannier90_tb", "pythtb", "kwant", "matrix"),
        required=True,
    )
    imported.add_argument("--input", type=Path, help="source file (.hr.dat, .tb.dat, or matrix file)")
    imported.add_argument(
        "--matrix-format",
        choices=("dense_npz", "scipy_sparse_npz", "matrix_market"),
        default="dense_npz",
        help="matrix input format for --provider matrix (default: dense NumPy NPZ)",
    )
    imported.add_argument(
        "--overlap-input",
        type=Path,
        help="separate overlap S file for sparse NPZ or Matrix Market inputs",
    )
    imported.add_argument(
        "--wsvec",
        type=Path,
        help="paired Wannier90 seedname_wsvec.dat for use_ws_distance interpolation",
    )
    imported.add_argument(
        "--max-wsvec-shifts",
        type=int,
        default=1_000_000,
        help="maximum total WS translations accepted (default: 1000000)",
    )
    imported.add_argument(
        "--max-wsvec-file-bytes",
        type=int,
        default=256 * 1024 * 1024,
        help="maximum WSVEC file size in bytes (default: 256 MiB)",
    )
    imported.add_argument(
        "--factory",
        help="Python model factory as path.py:callable or module:callable (PythTB/Kwant)",
    )
    imported.add_argument("--k-point", help="one reduced k-point, comma-separated (Wannier90/PythTB)")
    imported.add_argument("--params", help="finite scalar parameter dictionary as JSON")
    imported.add_argument("--metadata", type=Path, help="additional JSON metadata object (matrix provider)")
    imported.add_argument("--name", help="name for the imported Hamiltonian")
    imported.add_argument("--output", type=Path, required=True, help="destination .qalc bundle")
    imported.add_argument("--overwrite", action="store_true", help="replace an existing destination")
    imported.add_argument(
        "--max-uncompressed-bytes",
        type=int,
        default=256 * 1024 * 1024,
        help="maximum expanded size for a matrix .npz input (default: 256 MiB)",
    )

    inspect = commands.add_parser(
        "inspect",
        help="load, validate and summarize a .qalc bundle",
    )
    inspect.add_argument("bundle", type=Path, help="path to a .qalc bundle")
    inspect.add_argument(
        "--output",
        type=Path,
        default=Path("-"),
        help="write the JSON report to this path; '-' writes to stdout",
    )
    inspect.add_argument(
        "--max-uncompressed-bytes",
        type=int,
        default=256 * 1024 * 1024,
        help="maximum expanded archive size accepted when loading",
    )

    evaluate = commands.add_parser(
        "evaluate",
        help="solve a saved matrix or evaluate a reconstructed source model",
    )
    evaluate.add_argument("bundle", type=Path, help="path to a validated .qalc bundle")
    evaluate.add_argument(
        "--k-point",
        help="new reduced-coordinate k-point for reconstructable Wannier90 bundles",
    )
    evaluate.add_argument(
        "--eigenpairs",
        type=int,
        help="number of eigenpairs to compute (default: min(6, dimension))",
    )
    evaluate.add_argument(
        "--which",
        choices=("SA", "LA", "SM", "LM"),
        default="SA",
        help="eigenvalue selection (default: smallest algebraic)",
    )
    evaluate.add_argument("--sigma", type=float, help="optional shift for shift-invert selection")
    evaluate.add_argument(
        "--output",
        type=Path,
        default=Path("-"),
        help="write the JSON report to this path; '-' writes to stdout",
    )
    evaluate.add_argument(
        "--max-uncompressed-bytes",
        type=int,
        default=256 * 1024 * 1024,
        help="maximum expanded archive size accepted when loading",
    )

    export = commands.add_parser(
        "export",
        help="export a validated .qalc bundle to a standard matrix format",
    )
    export.add_argument("bundle", type=Path, help="path to a validated .qalc bundle")
    export.add_argument(
        "--matrix-format",
        choices=("scipy_sparse_npz", "matrix_market", "dense_npz"),
        default="scipy_sparse_npz",
        help="output format (default: SciPy CSR sparse NPZ)",
    )
    export.add_argument("--output", type=Path, required=True, help="Hamiltonian output file")
    export.add_argument(
        "--overlap-output",
        type=Path,
        help="separate overlap S output for sparse NPZ or Matrix Market",
    )
    export.add_argument(
        "--metadata-output",
        type=Path,
        help="optional JSON provenance sidecar (auxiliary arrays remain in the .qalc bundle)",
    )
    export.add_argument(
        "--max-uncompressed-bytes",
        type=int,
        default=256 * 1024 * 1024,
        help="maximum expanded archive size accepted when loading the bundle",
    )
    export.add_argument(
        "--max-dense-bytes",
        type=int,
        default=512 * 1024 * 1024,
        help="maximum estimated H/S bytes before dense allocation (default: 512 MiB)",
    )
    export.add_argument("--overwrite", action="store_true", help="replace existing output files")

    serve = commands.add_parser("serve", help="start the local FastAPI service")
    serve.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000, help="TCP port (default: 8000)")
    serve.add_argument("--reload", action="store_true", help="enable development auto-reload")
    serve.add_argument(
        "--log-level",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
        default="info",
    )
    return parser


def _load_request(path: Path) -> dict[str, Any]:
    """Read a JSON object from disk and reject non-object request roots."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"request file is not valid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError("request JSON root must be an object")
    return payload


def _write_json(payload: Any, destination: Path) -> None:
    """Write finite, standards-compliant JSON to stdout or a file."""
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if str(destination) == "-":
        sys.stdout.write(rendered)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(rendered, encoding="utf-8")


def _engines_command(args: argparse.Namespace) -> int:
    """List all first-party physics engines."""
    from qalc_engines import list_engines

    engines = list_engines()
    if args.json:
        _write_json(engines, Path("-"))
    else:
        for item in engines:
            sys.stdout.write(f'{item["id"]} — {item["name"]}\n')
            sys.stdout.write(f'  {item["scientific_scope"]}\n')
    return 0


def _engine_info_command(args: argparse.Namespace) -> int:
    """Show the interface and scientific scope of one engine."""
    from qalc_engines import get_engine_info

    info = get_engine_info(args.engine_id)
    if args.json:
        _write_json(info, Path("-"))
    else:
        sys.stdout.write(f'{info["name"]} [{info["id"]}]\n')
        sys.stdout.write(f'Kind: {info["kind"]}\n')
        sys.stdout.write(f'Model families: {", ".join(info["model_families"])}\n')
        sys.stdout.write(f'Operations: {", ".join(info["operations"])}\n')
        sys.stdout.write(f'Scope: {info["scientific_scope"]}\n')
        if not info["runtime"]["available"]:
            sys.stdout.write(f'Unavailable requirements: {", ".join(info["runtime"]["missing_requirements"])}\n')
            sys.stdout.write(f'Install: {info["runtime"]["install_hint"]}\n')
    return 0


def _engine_run_command(args: argparse.Namespace) -> int:
    """Run a named engine and emit the common QALC result envelope."""
    from qalc_engines import run_engine

    config = _load_request(args.config)
    report = run_engine(args.engine_id, config)
    _write_json(report, args.output)
    return 0


def _experiment_run_command(args: argparse.Namespace) -> int:
    """Execute a bounded-concurrency multi-engine experiment."""
    from qalc_engines import run_experiment

    config = _load_request(args.config)
    report = run_experiment(config)
    _write_json(report, args.output)
    return 0 if report["status"] == "succeeded" else 1


def _experiment_ingest_artifacts_command(args: argparse.Namespace) -> int:
    """Ingest supported typed artifacts from a finished experiment report."""
    from qalc_engines import ingest_experiment_artifacts

    experiment_result = _load_request(args.input)
    report = ingest_experiment_artifacts(experiment_result, args.store)
    _write_json(report, args.output)
    return 0 if report["status"] in {"ingested", "no_artifacts"} else 1


def _artifact_validate_command(args: argparse.Namespace) -> int:
    """Validate a typed scientific artifact and report its stable fingerprint."""
    from qalc_engines import artifact_sha256, validate_artifact

    artifact = _load_request(args.input)
    normalized = validate_artifact(artifact)
    digest = artifact_sha256(normalized)
    if args.normalized_output is not None:
        _write_json(normalized, args.normalized_output)
    _write_json({
        "status": "valid",
        "schema": normalized["schema"],
        "schema_version": normalized["schema_version"],
        "artifact_id": normalized["artifact_id"],
        "artifact_type": normalized["artifact_type"],
        "artifact_sha256": digest,
        "normalized_output": (
            None if args.normalized_output is None else str(args.normalized_output)
        ),
    }, Path("-"))
    return 0


def _artifact_extract_superatom_radial_command(args: argparse.Namespace) -> int:
    """Extract one typed radial eigensystem from a saved Superatom run result."""
    from qalc_engines import artifact_sha256, extract_superatom_radial_eigensystem

    engine_result = _load_request(args.input)
    artifact = extract_superatom_radial_eigensystem(
        engine_result,
        args.calculation_id,
        artifact_id=args.artifact_id,
    )
    _write_json(artifact, args.output)
    _write_json({
        "status": "extracted",
        "artifact_id": artifact["artifact_id"],
        "artifact_type": artifact["artifact_type"],
        "artifact_sha256": artifact_sha256(artifact),
        "output": str(args.output),
    }, Path("-"))
    return 0


def _artifact_extract_qalc_core_validation_command(args: argparse.Namespace) -> int:
    """Extract a validation-scope artifact from a completed QALC Core run."""
    from qalc_engines import artifact_sha256, extract_qalc_core_validation_report

    engine_result = _load_request(args.input)
    artifact = extract_qalc_core_validation_report(
        engine_result,
        artifact_id=args.artifact_id,
    )
    _write_json(artifact, args.output)
    _write_json({
        "status": "extracted",
        "artifact_id": artifact["artifact_id"],
        "artifact_type": artifact["artifact_type"],
        "artifact_sha256": artifact_sha256(artifact),
        "output": str(args.output),
        "validation_scope": artifact["scientific_context"]["validation"]["scope"],
    }, Path("-"))
    return 0


def _artifact_extract_qalc_core_wavefunction_command(args: argparse.Namespace) -> int:
    """Extract the final periodic-chain wavefunction from a QALC Core result."""
    from qalc_engines import artifact_sha256, extract_qalc_core_wavefunction_state

    artifact = extract_qalc_core_wavefunction_state(
        _load_request(args.input),
        artifact_id=args.artifact_id,
    )
    _write_json(artifact, args.output)
    _write_json({
        "status": "extracted",
        "artifact_id": artifact["artifact_id"],
        "artifact_type": artifact["artifact_type"],
        "artifact_sha256": artifact_sha256(artifact),
        "output": str(args.output),
    }, Path("-"))
    return 0


def _artifact_extract_qalc_core_hamiltonian_command(args: argparse.Namespace) -> int:
    """Reconstruct a periodic-chain Hamiltonian from a verified QALC Core input."""
    from qalc_engines import artifact_sha256, extract_qalc_core_hamiltonian_matrix

    artifact = extract_qalc_core_hamiltonian_matrix(
        _load_request(args.input),
        artifact_id=args.artifact_id,
    )
    _write_json(artifact, args.output)
    _write_json({
        "status": "extracted",
        "artifact_id": artifact["artifact_id"],
        "artifact_type": artifact["artifact_type"],
        "artifact_sha256": artifact_sha256(artifact),
        "output": str(args.output),
        "reconstruction": "rebuilt from the hash-verified normalized input",
    }, Path("-"))
    return 0


def _artifact_diagonalize_command(args: argparse.Namespace) -> int:
    """Diagonalize one validated ordinary Hermitian Hamiltonian artifact."""
    from qalc_engines import (
        artifact_sha256,
        diagonalize_hermitian_hamiltonian_artifact,
    )

    spectrum, eigensystem = diagonalize_hermitian_hamiltonian_artifact(
        _load_request(args.input),
        tolerance=args.tolerance,
    )
    _write_json(spectrum, args.spectrum_output)
    _write_json(eigensystem, args.eigensystem_output)
    _write_json({
        "status": "diagonalized",
        "spectrum": {
            "artifact_id": spectrum["artifact_id"],
            "artifact_type": spectrum["artifact_type"],
            "artifact_sha256": artifact_sha256(spectrum),
            "output": str(args.spectrum_output),
        },
        "eigensystem": {
            "artifact_id": eigensystem["artifact_id"],
            "artifact_type": eigensystem["artifact_type"],
            "artifact_sha256": artifact_sha256(eigensystem),
            "output": str(args.eigensystem_output),
        },
        "validation": eigensystem["scientific_context"]["validation"],
    }, Path("-"))
    return 0


def _artifact_store_put_command(args: argparse.Namespace) -> int:
    """Validate and store an artifact by its canonical content hash."""
    from qalc_engines import ArtifactStore

    result = ArtifactStore(args.store).put(_load_request(args.input))
    _write_json(result, Path("-"))
    return 0


def _artifact_store_get_command(args: argparse.Namespace) -> int:
    """Retrieve an indexed artifact after validating its content and manifest metadata."""
    from qalc_engines import ArtifactStore

    store_root = args.store.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if output_path == store_root or store_root in output_path.parents:
        raise ValueError(
            "artifact export output must be outside the artifact store directory"
        )
    artifact = ArtifactStore(args.store).get(args.sha256)
    _write_json(artifact, output_path)
    _write_json({
        "status": "retrieved",
        "sha256": args.sha256,
        "artifact_id": artifact["artifact_id"],
        "artifact_type": artifact["artifact_type"],
        "output": str(output_path),
    }, Path("-"))
    return 0


def _artifact_store_list_command(args: argparse.Namespace) -> int:
    """List indexed artifact metadata without loading array payloads."""
    from qalc_engines import ArtifactStore

    entries = ArtifactStore(args.store).list()
    _write_json({
        "status": "ok",
        "object_count": len(entries),
        "objects": entries,
    }, Path("-"))
    return 0


def _artifact_store_verify_command(args: argparse.Namespace) -> int:
    """Verify every indexed artifact and report orphaned object files."""
    from qalc_engines import ArtifactStore

    result = ArtifactStore(args.store).verify()
    _write_json(result, Path("-"))
    return 0 if result["status"] in {"empty", "valid"} else 1


def _workflow_run_command(args: argparse.Namespace) -> int:
    """Execute a dependency-aware QALC research workflow."""
    from qalc_engines import run_research_workflow

    report = run_research_workflow(_load_request(args.config))
    _write_json(report, args.output)
    return 0 if report["status"] == "succeeded" else 1


def _project_init_command(args: argparse.Namespace) -> int:
    """Initialize a portable local QALC research project."""
    from qalc_engines import ProjectWorkspace

    workspace = ProjectWorkspace.create(
        args.root,
        project_id=args.id,
        title=args.title,
        description=args.description,
    )
    _write_json({
        "status": "created",
        "project_id": args.id,
        "title": args.title,
        "root": str(workspace.root),
        "manifest": str(workspace.manifest_path),
    }, Path("-"))
    return 0


def _project_run_command(args: argparse.Namespace) -> int:
    """Run an experiment, preserve its report, and ingest supported artifacts."""
    from qalc_engines import ProjectWorkspace, run_experiment

    workspace = ProjectWorkspace.open(args.root)
    result = run_experiment(_load_request(args.config))
    addition = workspace.add_experiment_result(result)
    _write_json({
        "status": "saved",
        "project_id": addition["project_id"],
        "experiment_id": addition["experiment_id"],
        "execution_status": result["status"],
        "ingestion_status": addition["experiment_status"],
        "result_sha256": addition["result_sha256"],
        "ingestion_report_sha256": addition["ingestion_report_sha256"],
        "artifact_count": addition["artifact_count"],
        "skipped_count": addition["skipped_count"],
        "error_count": addition["error_count"],
        "project_root": str(workspace.root),
    }, Path("-"))
    return 0 if result["status"] == "succeeded" and addition["error_count"] == 0 else 1


def _project_add_experiment_command(args: argparse.Namespace) -> int:
    """Preserve and ingest a previously executed experiment result."""
    from qalc_engines import ProjectWorkspace

    workspace = ProjectWorkspace.open(args.root)
    result = _load_request(args.input)
    addition = workspace.add_experiment_result(result)
    _write_json(addition, Path("-"))
    return 0 if addition["error_count"] == 0 else 1


def _project_run_workflow_command(args: argparse.Namespace) -> int:
    """Run a dependency-aware DAG and preserve its outputs in the local project."""
    from qalc_engines import ProjectWorkspace, run_research_workflow

    workspace = ProjectWorkspace.open(args.root)
    result = run_research_workflow(_load_request(args.config))
    addition = workspace.add_workflow_result(result)
    _write_json({
        "status": "saved",
        "project_id": addition["project_id"],
        "workflow_id": addition["workflow_id"],
        "execution_status": result["status"],
        "result_sha256": addition["result_sha256"],
        "artifact_count": addition["artifact_count"],
        "skipped_count": addition["skipped_count"],
        "error_count": addition["error_count"],
        "project_root": str(workspace.root),
    }, Path("-"))
    return 0 if result["status"] == "succeeded" and addition["error_count"] == 0 else 1


def _project_add_workflow_command(args: argparse.Namespace) -> int:
    """Preserve and store a previously executed dependency-aware workflow."""
    from qalc_engines import ProjectWorkspace

    workspace = ProjectWorkspace.open(args.root)
    result = _load_request(args.input)
    addition = workspace.add_workflow_result(result)
    _write_json(addition, Path("-"))
    return 0 if addition["error_count"] == 0 else 1


def _project_list_workflows_command(args: argparse.Namespace) -> int:
    """List preserved workflow DAG runs without loading result/artifact payloads."""
    from qalc_engines import ProjectWorkspace

    workspace = ProjectWorkspace.open(args.root)
    entries = workspace.list_workflows()
    _write_json({
        "status": "ok",
        "project_id": workspace.describe()["project"]["id"],
        "workflow_count": len(entries),
        "workflows": entries,
    }, Path("-"))
    return 0


def _project_run_workflow_command(args: argparse.Namespace) -> int:
    """Run a dependency-aware DAG and preserve its outputs in the local project."""
    from qalc_engines import ProjectWorkspace, run_research_workflow

    workspace = ProjectWorkspace.open(args.root)
    result = run_research_workflow(_load_request(args.config))
    addition = workspace.add_workflow_result(result)
    _write_json({
        "status": "saved",
        "project_id": addition["project_id"],
        "workflow_id": addition["workflow_id"],
        "execution_status": result["status"],
        "result_sha256": addition["result_sha256"],
        "artifact_count": addition["artifact_count"],
        "skipped_count": addition["skipped_count"],
        "error_count": addition["error_count"],
        "project_root": str(workspace.root),
    }, Path("-"))
    return 0 if result["status"] == "succeeded" and addition["error_count"] == 0 else 1


def _project_add_workflow_command(args: argparse.Namespace) -> int:
    """Preserve and store a previously executed dependency-aware workflow."""
    from qalc_engines import ProjectWorkspace

    workspace = ProjectWorkspace.open(args.root)
    result = _load_request(args.input)
    addition = workspace.add_workflow_result(result)
    _write_json(addition, Path("-"))
    return 0 if addition["error_count"] == 0 else 1


def _project_list_workflows_command(args: argparse.Namespace) -> int:
    """List preserved workflow DAG runs without loading result/artifact payloads."""
    from qalc_engines import ProjectWorkspace

    workspace = ProjectWorkspace.open(args.root)
    entries = workspace.list_workflows()
    _write_json({
        "status": "ok",
        "project_id": workspace.describe()["project"]["id"],
        "workflow_count": len(entries),
        "workflows": entries,
    }, Path("-"))
    return 0


def _project_list_command(args: argparse.Namespace) -> int:
    """List saved project experiments without loading result payloads."""
    from qalc_engines import ProjectWorkspace

    workspace = ProjectWorkspace.open(args.root)
    entries = workspace.list_experiments()
    _write_json({
        "status": "ok",
        "project_id": workspace.describe()["project"]["id"],
        "experiment_count": len(entries),
        "experiments": entries,
    }, Path("-"))
    return 0


def _project_verify_command(args: argparse.Namespace) -> int:
    """Verify project manifests, result/report links and the artifact store."""
    from qalc_engines import ProjectWorkspace

    result = ProjectWorkspace.open(args.root).verify()
    _write_json(result, Path("-"))
    return 0 if result["status"] in {"valid", "empty"} else 1


def _run_command(args: argparse.Namespace) -> int:
    """Validate a request, invoke the same simulation path as the HTTP API, and emit JSON."""
    from fastapi import HTTPException
    from pydantic import ValidationError

    from main_api import SimulationRequest, simulate

    try:
        payload = _load_request(args.request) if args.request is not None else {}
        overrides = {
            "model": args.model,
            "steps": args.steps,
            "dt": args.dt,
            "n_sites": args.n_sites,
            "hopping_eV": args.hopping_eV,
            "onsite_eV": args.onsite_eV,
            "lattice_spacing": args.lattice_spacing,
            "order": args.order,
            "flux_density": args.flux_density,
            "mass_offset": args.mass_offset,
            "exchange_eV": args.exchange_eV,
            "norm_tolerance": args.norm_tolerance,
            "relative_energy_tolerance": args.relative_energy_tolerance,
        }
        payload.update({key: value for key, value in overrides.items() if value is not None})
        request = SimulationRequest.model_validate(payload)
        result = simulate(request)
        _write_json(result, args.output)
        return 0
    except HTTPException as exc:
        error = {
            "status": "error",
            "http_status": int(exc.status_code),
            "detail": exc.detail,
        }
        sys.stderr.write(json.dumps(error, indent=2, allow_nan=False) + "\n")
        return 2
    except (ValidationError, OSError, ValueError, TypeError) as exc:
        sys.stderr.write(f"QALC input error: {exc}\n")
        return 2


def _serve_command(args: argparse.Namespace) -> int:
    """Start the existing FastAPI app through Uvicorn."""
    import uvicorn

    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        sys.stderr.write(
            "Warning: QALC's development API has no authentication or rate limiting; "
            "binding beyond loopback can expose it to other machines.\n"
        )
    uvicorn.run(
        "main_api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )
    return 0


def _parse_json_object(value: str, *, label: str) -> dict[str, Any]:
    """Parse a finite JSON object supplied on the command line."""
    def reject_constant(constant: str) -> None:
        raise ValueError(f"{label} contains non-standard JSON constant {constant}")

    try:
        result = json.loads(value, parse_constant=reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{label} is invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    if not isinstance(result, dict):
        raise ValueError(f"{label} must be a JSON object")
    return result


def _load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    """Load a JSON object from a UTF-8 file."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"could not read {label} file {path}: {exc}") from exc
    return _parse_json_object(raw, label=label)


def _parse_k_point(value: str | None) -> list[float] | None:
    """Parse one comma-separated reduced-coordinate k-point."""
    if value is None:
        return None
    try:
        point = [float(token.strip()) for token in value.split(",")]
    except ValueError as exc:
        raise ValueError("--k-point must be comma-separated numeric coordinates") from exc
    if not point or any(not math.isfinite(component) for component in point):
        raise ValueError("--k-point must contain only finite numeric coordinates")
    return point


def _load_model_factory(specification: str) -> Any:
    """Load and call a user-supplied Python factory.

    A factory is executable Python supplied by the user. The CLI deliberately
    does not sandbox it; only load source files and modules that the user trusts.
    """
    import importlib
    import importlib.util

    if not isinstance(specification, str) or ":" not in specification:
        raise ValueError("--factory must use path.py:callable or module:callable syntax")
    module_spec, attribute = specification.rsplit(":", 1)
    if not module_spec or not attribute.isidentifier():
        raise ValueError("--factory must identify a module and a callable name")

    source_path = Path(module_spec)
    if source_path.is_file():
        resolved = source_path.resolve()
        module_name = "_qalc_user_model_" + str(abs(hash(str(resolved))))
        spec = importlib.util.spec_from_file_location(module_name, resolved)
        if spec is None or spec.loader is None:
            raise ValueError(f"could not load model factory source file: {resolved}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
    else:
        try:
            module = importlib.import_module(module_spec)
        except ImportError as exc:
            raise ValueError(f"could not import model factory module {module_spec!r}: {exc}") from exc

    factory = getattr(module, attribute, None)
    if not callable(factory):
        raise ValueError(f"model factory {specification!r} does not name a callable")
    try:
        return factory()
    except Exception as exc:
        raise ValueError(f"model factory {specification!r} failed: {exc}") from exc


def _load_dense_matrix_npz(
    path: Path,
    *,
    max_uncompressed_bytes: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load dense H and optional S only after checking the NPZ archive envelope."""
    if (
        isinstance(max_uncompressed_bytes, bool)
        or not isinstance(max_uncompressed_bytes, int)
        or max_uncompressed_bytes < 1
    ):
        raise ValueError("--max-uncompressed-bytes must be a positive integer")

    try:
        with zipfile.ZipFile(path, mode="r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise ValueError("matrix .npz contains duplicate archive entries")
            if "H.npy" not in names or set(names) - {"H.npy", "S.npy"}:
                raise ValueError(
                    "matrix .npz must contain H.npy and optional S.npy only"
                )
            total_size = sum(info.file_size for info in infos)
            if total_size > max_uncompressed_bytes:
                raise ValueError(
                    f"matrix .npz expands to {total_size} bytes, exceeding "
                    f"--max-uncompressed-bytes={max_uncompressed_bytes}"
                )
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError(f"matrix input is not a valid .npz archive: {exc}") from exc

    try:
        with np.load(path, allow_pickle=False) as archive:
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise ValueError("matrix input must be an .npz file")
            keys = set(archive.files)
            if "H" not in keys or keys - {"H", "S"}:
                raise ValueError("matrix .npz must contain H and optional S arrays only")
            hamiltonian = np.asarray(archive["H"])
            overlap = np.asarray(archive["S"]) if "S" in keys else None
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(f"could not read matrix .npz input {path}: {exc}") from exc

    return hamiltonian, overlap


def _load_scipy_sparse_npz(
    path: Path,
    *,
    max_uncompressed_bytes: int,
):
    """Load a CSR/CSC archive using the same structural validator as .qalc bundles."""
    from qalc_bundle import BundleError, _load_sparse_npz_bytes

    if (
        isinstance(max_uncompressed_bytes, bool)
        or not isinstance(max_uncompressed_bytes, int)
        or max_uncompressed_bytes < 1
    ):
        raise ValueError("--max-uncompressed-bytes must be a positive integer")
    try:
        file_bytes = path.stat().st_size
        if file_bytes > max_uncompressed_bytes:
            raise ValueError(
                f"SciPy sparse NPZ input is {file_bytes} bytes, exceeding "
                f"--max-uncompressed-bytes={max_uncompressed_bytes}"
            )
        payload = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"could not read SciPy sparse NPZ input {path}: {exc}") from exc
    try:
        return _load_sparse_npz_bytes(
            payload,
            max_uncompressed_bytes=max_uncompressed_bytes,
            label="SciPy sparse NPZ input",
            allowed_formats=("csr", "csc"),
        )
    except BundleError as exc:
        raise ValueError(str(exc)) from exc


def _load_matrix_market_file(
    path: Path,
    *,
    max_file_bytes: int,
):
    """Load a square Matrix Market coordinate matrix after a conservative preflight."""
    if (
        isinstance(max_file_bytes, bool)
        or not isinstance(max_file_bytes, int)
        or max_file_bytes < 1
    ):
        raise ValueError("--max-uncompressed-bytes must be a positive integer")
    try:
        file_bytes = path.stat().st_size
    except OSError as exc:
        raise ValueError(f"could not stat Matrix Market input {path}: {exc}") from exc
    if file_bytes < 1:
        raise ValueError("Matrix Market input must not be empty")
    if file_bytes > max_file_bytes:
        raise ValueError(
            f"Matrix Market input is {file_bytes} bytes, exceeding "
            f"--max-uncompressed-bytes={max_file_bytes}"
        )

    try:
        with path.open("r", encoding="ascii") as stream:
            banner = stream.readline().strip().lower().split()
            if (
                len(banner) != 5
                or banner[:3] != ["%%matrixmarket", "matrix", "coordinate"]
                or banner[3] not in {"real", "complex", "integer", "pattern"}
                or banner[4] not in {"general", "symmetric", "hermitian", "skew-symmetric"}
            ):
                raise ValueError(
                    "Matrix Market input must use coordinate format with a supported "
                    "real/complex/integer/pattern field and symmetry declaration"
                )
            dimensions = None
            for line in stream:
                stripped = line.strip()
                if not stripped or stripped.startswith("%"):
                    continue
                dimensions = stripped.split()
                break
            if dimensions is None or len(dimensions) != 3:
                raise ValueError("Matrix Market input has no valid coordinate size line")
            try:
                rows, columns, entries = (int(value) for value in dimensions)
            except ValueError as exc:
                raise ValueError(
                    "Matrix Market dimensions and entry count must be integers"
                ) from exc
            if rows < 1 or columns < 1 or entries < 0:
                raise ValueError("Matrix Market dimensions must be positive and entries nonnegative")
            if rows != columns:
                raise ValueError(
                    f"Matrix Market Hamiltonian must be square; got {rows}x{columns}"
                )
            pointer_bytes = (rows + 1) * np.dtype(np.intp).itemsize
            if pointer_bytes > max_file_bytes:
                raise ValueError(
                    f"Matrix Market dimensions require a CSR pointer array of {pointer_bytes} bytes, "
                    f"exceeding --max-uncompressed-bytes={max_file_bytes}"
                )
            max_entries = max(1, max_file_bytes // 64)
            if entries > max_entries:
                raise ValueError(
                    f"Matrix Market declares {entries} entries, exceeding the safe preflight "
                    f"limit {max_entries} derived from --max-uncompressed-bytes={max_file_bytes}"
                )
    except UnicodeDecodeError as exc:
        raise ValueError("Matrix Market input must be an ASCII text file") from exc

    try:
        from scipy import io as scipy_io
        from scipy import sparse as scipy_sparse
        if banner[3] == "integer":
            # SciPy releases differ in when Matrix Market duplicate coordinates
            # are coalesced. Older mmread versions can sum them in int64 before
            # returning a COO matrix, silently wrapping large integer sums.
            # Change only the numeric field declaration in a temporary stream
            # so all versions parse and coalesce in float64/complex128 space.
            with tempfile.TemporaryFile(mode="w+b") as normalized:
                with path.open("rb") as source:
                    source.readline()
                    normalized.write(
                        f"%%MatrixMarket matrix coordinate real {banner[4]}\n".encode("ascii")
                    )
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        normalized.write(chunk)
                normalized.seek(0)
                matrix = scipy_io.mmread(normalized)
        else:
            matrix = scipy_io.mmread(path)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"could not parse Matrix Market input {path}: {exc}") from exc
    if not scipy_sparse.issparse(matrix):
        raise ValueError("Matrix Market input must be a coordinate sparse matrix")
    if matrix.shape != (rows, columns):
        raise ValueError(
            f"Matrix Market parsed shape {matrix.shape} does not match header {(rows, columns)}"
        )
    if not np.all(np.isfinite(matrix.data)):
        raise ValueError("Matrix Market input contains non-finite stored values")

    # Promote before CSR conversion: COO -> CSR coalesces duplicate coordinates.
    # For an integer Matrix Market file, doing this in int64 can wrap silently.
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = scipy_sparse.csr_matrix(
            matrix.astype(np.complex128, copy=False)
        )
        matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    if not np.all(np.isfinite(matrix.data)):
        raise ValueError(
            "Matrix Market input contains non-finite values after duplicate entries were combined"
        )
    return matrix


def _import_command(args: argparse.Namespace) -> int:
    """Import one external finite/Bloch matrix and write a validated .qalc bundle."""
    from qalc_bundle import save_model_bundle
    from qalc_integrations import (
        from_external_matrix,
        from_kwant,
        from_pythtb,
        read_wannier90_hr,
        read_wannier90_tb,
    )

    provider = args.provider
    if provider != "matrix" and args.matrix_format != "dense_npz":
        raise ValueError("--matrix-format is supported only with --provider matrix")
    if provider != "matrix" and args.overlap_input is not None:
        raise ValueError("--overlap-input is supported only with --provider matrix")
    if args.overlap_input is not None and args.matrix_format not in {
        "scipy_sparse_npz", "matrix_market"
    }:
        raise ValueError(
            "--overlap-input requires --matrix-format scipy_sparse_npz or matrix_market"
        )
    point = _parse_k_point(args.k_point)
    params = {} if args.params is None else _parse_json_object(args.params, label="--params")
    extra_metadata = {} if args.metadata is None else _load_json_object(
        args.metadata,
        label="--metadata",
    )
    if args.metadata is not None and provider != "matrix":
        raise ValueError("--metadata is currently supported only with --provider matrix")
    if args.wsvec is not None and provider not in {"wannier90", "wannier90_tb"}:
        raise ValueError("--wsvec is supported only with Wannier90 HR/TB providers")

    if provider in {"wannier90", "wannier90_tb", "matrix"}:
        if args.input is None or args.factory is not None:
            raise ValueError(f"--provider {provider} requires --input and does not use --factory")
    else:
        if args.factory is None or args.input is not None:
            raise ValueError(f"--provider {provider} requires --factory and does not use --input")

    if provider == "wannier90":
        if point is None:
            raise ValueError("Wannier90 import requires --k-point in reduced reciprocal coordinates")
        if params:
            raise ValueError("--params is not used by the Wannier90 hr.dat importer")
        if args.metadata is not None:
            raise ValueError("--metadata is not used by the Wannier90 importer")
        if args.wsvec is not None and provider != "wannier90":
            raise ValueError("--wsvec is supported only with --provider wannier90")
        hr = read_wannier90_hr(
            args.input,
            wsvec_path=args.wsvec,
            max_total_ws_shifts=args.max_wsvec_shifts,
            max_wsvec_file_bytes=args.max_wsvec_file_bytes,
        )
        imported = hr.to_qalc(
            point,
            name=args.name or "Wannier90 Bloch Hamiltonian",
        )

    elif provider == "wannier90_tb":
        if point is None:
            raise ValueError("Wannier90 TB import requires --k-point in reduced reciprocal coordinates")
        if params:
            raise ValueError("--params is not used by the Wannier90 TB importer")
        if args.metadata is not None:
            raise ValueError("--metadata is not used by the Wannier90 TB importer")
        tb_model = read_wannier90_tb(
            args.input,
            wsvec_path=args.wsvec,
            max_total_ws_shifts=args.max_wsvec_shifts,
            max_wsvec_file_bytes=args.max_wsvec_file_bytes,
        )
        imported = tb_model.to_qalc(
            point,
            name=args.name or "Wannier90 TB Bloch Hamiltonian",
        )

    elif provider == "pythtb":
        if args.metadata is not None:
            raise ValueError("--metadata is not used by the PythTB adapter")
        model = _load_model_factory(args.factory)
        imported = from_pythtb(
            model,
            k_point=point,
            params=params,
            name=args.name or "PythTB Hamiltonian",
        )

    elif provider == "kwant":
        if point is not None:
            raise ValueError("--k-point is not used by the finite-system Kwant adapter")
        if args.metadata is not None:
            raise ValueError("--metadata is not used by the Kwant adapter")
        model = _load_model_factory(args.factory)
        imported = from_kwant(
            model,
            params=params,
            name=args.name or "Kwant Hamiltonian",
        )

    else:
        if point is not None or args.factory is not None:
            raise ValueError("matrix import uses --input and does not use --factory or --k-point")
        if args.matrix_format == "scipy_sparse_npz":
            hamiltonian = _load_scipy_sparse_npz(
                args.input,
                max_uncompressed_bytes=args.max_uncompressed_bytes,
            )
            overlap = (
                _load_scipy_sparse_npz(
                    args.overlap_input,
                    max_uncompressed_bytes=args.max_uncompressed_bytes,
                )
                if args.overlap_input is not None
                else None
            )
            source_provider = "SciPy sparse NPZ"
        elif args.matrix_format == "matrix_market":
            hamiltonian = _load_matrix_market_file(
                args.input,
                max_file_bytes=args.max_uncompressed_bytes,
            )
            overlap = (
                _load_matrix_market_file(
                    args.overlap_input,
                    max_file_bytes=args.max_uncompressed_bytes,
                )
                if args.overlap_input is not None
                else None
            )
            source_provider = "Matrix Market"
        else:
            if args.overlap_input is not None:
                raise ValueError(
                    "--overlap-input requires --matrix-format scipy_sparse_npz or matrix_market"
                )
            hamiltonian, overlap = _load_dense_matrix_npz(
                args.input,
                max_uncompressed_bytes=args.max_uncompressed_bytes,
            )
            source_provider = "NumPy NPZ"
        if params:
            if "parameters" in extra_metadata and not isinstance(extra_metadata["parameters"], dict):
                raise ValueError("--metadata parameters must be a JSON object")
            merged_params = dict(extra_metadata.get("parameters", {}))
            merged_params.update(params)
            extra_metadata["parameters"] = merged_params
        imported = from_external_matrix(
            hamiltonian,
            provider=source_provider,
            name=args.name or "Imported matrix Hamiltonian",
            metadata=extra_metadata,
            overlap=overlap,
        )

    saved_path = save_model_bundle(
        imported,
        args.output,
        overwrite=args.overwrite,
    )
    report = {
        "status": "imported",
        "bundle": str(saved_path),
        "provider": imported.metadata.get("provider"),
        "dimension": imported.hamiltonian.dimension,
        "overlap_present": imported.hamiltonian.overlap is not None,
        "auxiliary_arrays": {
            name: {
                "shape": list(array.shape),
                "dtype": array.dtype.str,
            }
            for name, array in imported.auxiliary_arrays.items()
        },
        "validation": imported.validation.to_dict(),
    }
    _write_json(report, Path("-"))
    return 0


def _inspect_command(args: argparse.Namespace) -> int:
    """Load a .qalc bundle, revalidate it and emit a machine-readable summary."""
    from qalc_bundle import load_model_bundle

    imported = load_model_bundle(
        args.bundle,
        max_uncompressed_bytes=args.max_uncompressed_bytes,
    )
    matrix = imported.hamiltonian.assemble(format="csr")
    overlap = imported.hamiltonian.overlap
    report = {
        "status": "valid",
        "bundle": str(args.bundle),
        "name": imported.hamiltonian.name,
        "dimension": imported.hamiltonian.dimension,
        "hamiltonian": {
            "storage": "CSR",
            "nonzero_entries": int(matrix.nnz),
            "hermiticity_residual": imported.validation.hermiticity_residual,
        },
        "overlap": None if overlap is None else {
            "storage": "CSR",
            "nonzero_entries": int(overlap.nnz),
        },
        "generalized_eigenproblem": overlap is not None,
        "auxiliary_arrays": {
            name: {
                "shape": list(array.shape),
                "dtype": array.dtype.str,
            }
            for name, array in imported.auxiliary_arrays.items()
        },
        "metadata": imported.metadata,
        "validation": imported.validation.to_dict(),
    }
    _write_json(report, args.output)
    return 0


def _evaluate_command(args: argparse.Namespace) -> int:
    """Evaluate a stored matrix or reconstruct a Wannier90 model at a new k-point."""
    from qalc_bundle import load_model_bundle
    from qalc_integrations import (
        from_external_matrix,
        reconstruct_pythtb_model,
        reconstruct_wannier90_hr,
        reconstruct_wannier90_tb,
    )

    imported = load_model_bundle(
        args.bundle,
        max_uncompressed_bytes=args.max_uncompressed_bytes,
    )
    provider = imported.metadata.get("provider")
    point = _parse_k_point(args.k_point)
    evaluation = imported
    evaluation_mode = "stored_import_matrix"
    position_operator = None

    if point is not None:
        if provider == "Wannier90":
            if len(point) != 3:
                raise ValueError(
                    "Wannier90 --k-point must contain exactly three reduced coordinates"
                )
            if imported.metadata.get("source_format") == "seedname_tb.dat":
                restored_tb = reconstruct_wannier90_tb(imported)
                matrix = restored_tb.hamiltonian.bloch_hamiltonian(point)
                position_operator = restored_tb.position_operator_bloch(point)
            else:
                restored_hr = reconstruct_wannier90_hr(imported)
                matrix = restored_hr.bloch_hamiltonian(point)
        elif provider == "PythTB":
            restored_pythtb = reconstruct_pythtb_model(imported)
            snapshot = imported.metadata["source_model_snapshot"]
            periodic_dimension = int(snapshot["periodic_dimension"])
            if periodic_dimension < 1:
                raise ValueError(
                    "PythTB finite models have no reciprocal-space k-point to evaluate"
                )
            if len(point) != periodic_dimension:
                raise ValueError(
                    f"PythTB --k-point must contain exactly {periodic_dimension} reduced coordinates"
                )
            evaluated = np.asarray(
                restored_pythtb.hamiltonian(
                    k_pts=np.asarray(point, dtype=np.float64).reshape(1, -1),
                    flatten_spin_axis=True,
                ),
                dtype=np.complex128,
            )
            expected_shape = (
                1,
                imported.hamiltonian.dimension,
                imported.hamiltonian.dimension,
            )
            if evaluated.shape != expected_shape or not (
                np.all(np.isfinite(evaluated.real))
                and np.all(np.isfinite(evaluated.imag))
            ):
                raise ValueError(
                    f"PythTB returned an invalid new-k Hamiltonian shape or values; expected {expected_shape}"
                )
            matrix = evaluated[0]
        else:
            raise ValueError(
                "--k-point is supported only for reconstructable Wannier90 or PythTB source bundles"
            )
        evaluation_mode = "reconstructed_source_model_at_k_point"
        evaluation = from_external_matrix(
            matrix,
            provider=str(provider),
            name=imported.hamiltonian.name,
            metadata={
                "energy_unit": imported.metadata.get("energy_unit", "eV"),
                "basis_order": imported.metadata.get(
                    "basis_order",
                    imported.metadata.get("basis", "source model order"),
                ),
                "k_point_reduced": point,
                "source_bundle": str(args.bundle),
                "evaluation_mode": evaluation_mode,
            },
        )

    hamiltonian = evaluation.hamiltonian
    dimension = hamiltonian.dimension
    count = min(6, dimension) if args.eigenpairs is None else args.eigenpairs
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count < 1
        or count > dimension
    ):
        raise ValueError(f"--eigenpairs must be an integer between 1 and {dimension}")
    if args.sigma is not None and not math.isfinite(args.sigma):
        raise ValueError("--sigma must be finite")

    result = hamiltonian.eigenpairs(
        k=count,
        which=args.which,
        sigma=args.sigma,
    )
    matrix_csr = hamiltonian.assemble(format="csr")
    report: dict[str, Any] = {
        "status": "evaluated",
        "bundle": str(args.bundle),
        "provider": provider,
        "name": hamiltonian.name,
        "evaluation_mode": evaluation_mode,
        "k_point_reduced": (
            point if point is not None else imported.metadata.get("k_point_reduced")
        ),
        "dimension": dimension,
        "energy_unit": evaluation.metadata.get(
            "energy_unit",
            "not supplied; QALC performs no unit conversion",
        ),
        "basis_order": evaluation.metadata.get(
            "basis_order",
            evaluation.metadata.get("basis", "not supplied by the source bundle"),
        ),
        "generalized_eigenproblem": hamiltonian.generalized,
        "matrix": {
            "storage": "CSR",
            "nonzero_entries": int(matrix_csr.nnz),
            "hermiticity_residual": evaluation.validation.hermiticity_residual,
        },
        "eigensolver": {
            "method": result.method,
            "which": args.which,
            "sigma": args.sigma,
            "eigenpairs_returned": int(result.eigenvalues.size),
            "eigenvalues": [float(value) for value in result.eigenvalues],
            "residuals": [float(value) for value in result.residuals],
            "orthogonality_residual": result.orthogonality_residual,
        },
    }
    if position_operator is not None:
        report["position_operator"] = {
            "meaning": "Bloch position-operator matrices in Cartesian x, y, z components",
            "length_unit": "Angstrom",
            "shape": list(position_operator.shape),
            "component_frobenius_norms": [
                float(np.linalg.norm(component, ord="fro"))
                for component in position_operator
            ],
        }
    _write_json(report, args.output)
    return 0


def _staging_path(destination: Path) -> Path:
    """Create a temporary sibling path with the destination's file suffix."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=".qalc-export-",
        suffix=destination.suffix,
        dir=str(destination.parent),
    )
    os.close(descriptor)
    return Path(name)


def _export_command(args: argparse.Namespace) -> int:
    """Export validated H/S matrices without discarding generalized-overlap data."""
    from qalc_bundle import load_model_bundle

    imported = load_model_bundle(
        args.bundle,
        max_uncompressed_bytes=args.max_uncompressed_bytes,
    )
    matrix_format = args.matrix_format
    output = Path(args.output)
    overlap_output = args.overlap_output
    metadata_output = args.metadata_output
    overlap = imported.hamiltonian.overlap
    hamiltonian = imported.hamiltonian.assemble(format="csr")

    expected_suffix = ".mtx" if matrix_format == "matrix_market" else ".npz"
    if output.suffix.lower() != expected_suffix:
        raise ValueError(
            f"{matrix_format} export requires an output filename ending in {expected_suffix}"
        )
    if metadata_output is not None and metadata_output.suffix.lower() != ".json":
        raise ValueError("--metadata-output must end in .json")

    if matrix_format == "dense_npz":
        if overlap_output is not None:
            raise ValueError(
                "dense_npz stores H and optional S in one file; do not use --overlap-output"
            )
    else:
        if overlap is not None and overlap_output is None:
            raise ValueError(
                "this bundle contains an overlap matrix; pass --overlap-output so S is not lost"
            )
        if overlap is None and overlap_output is not None:
            raise ValueError("--overlap-output was supplied, but the bundle has no overlap matrix")
        if overlap_output is not None and Path(overlap_output).suffix.lower() != expected_suffix:
            raise ValueError(
                f"{matrix_format} overlap output must end in {expected_suffix}"
            )

    destinations = [output]
    if overlap_output is not None:
        destinations.append(Path(overlap_output))
    if metadata_output is not None:
        destinations.append(Path(metadata_output))
    resolved = [path.resolve() for path in destinations]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Hamiltonian, overlap and metadata outputs must be different files")
    source_bundle = Path(args.bundle).resolve()
    if source_bundle in resolved:
        raise ValueError("export outputs must not overwrite the source .qalc bundle")
    for path in destinations:
        if path.exists() and not args.overwrite:
            raise ValueError(f"destination already exists: {path}")
        if path.exists() and path.is_dir():
            raise ValueError(f"destination is a directory: {path}")

    if matrix_format == "dense_npz":
        limit = args.max_dense_bytes
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("--max-dense-bytes must be a positive integer")
        dense_bytes = int(
            hamiltonian.shape[0] * hamiltonian.shape[1] * hamiltonian.dtype.itemsize
        )
        if overlap is not None:
            dense_bytes += int(
                overlap.shape[0] * overlap.shape[1] * overlap.dtype.itemsize
            )
        if dense_bytes > limit:
            raise ValueError(
                f"dense H/S allocation would require approximately {dense_bytes} bytes, "
                f"exceeding --max-dense-bytes={limit}"
            )

    staged: list[tuple[Path, Path]] = []
    try:
        h_stage = _staging_path(output)
        staged.append((h_stage, output))
        s_stage = None
        if overlap_output is not None:
            s_destination = Path(overlap_output)
            s_stage = _staging_path(s_destination)
            staged.append((s_stage, s_destination))
        metadata_stage = None
        if metadata_output is not None:
            metadata_stage = _staging_path(Path(metadata_output))
            staged.append((metadata_stage, Path(metadata_output)))

        if matrix_format == "dense_npz":
            arrays = {"H": hamiltonian.toarray()}
            if overlap is not None:
                arrays["S"] = overlap.toarray()
            with h_stage.open("wb") as stream:
                np.savez(stream, **arrays)
        elif matrix_format == "scipy_sparse_npz":
            from scipy import sparse as scipy_sparse

            scipy_sparse.save_npz(h_stage, hamiltonian.tocsr(), compressed=True)
            if s_stage is not None:
                scipy_sparse.save_npz(s_stage, overlap.tocsr(), compressed=True)
        else:
            from scipy.io import mmwrite

            mmwrite(str(h_stage), hamiltonian.tocoo(), symmetry="general")
            if s_stage is not None:
                mmwrite(str(s_stage), overlap.tocoo(), symmetry="general")

        auxiliary_summary = {
            name: {"shape": list(array.shape), "dtype": array.dtype.str}
            for name, array in imported.auxiliary_arrays.items()
        }
        if metadata_stage is not None:
            metadata_payload = {
                "qalc_export": {
                    "metadata_schema": 1,
                    "source_bundle": str(args.bundle),
                    "source_model_name": imported.hamiltonian.name,
                    "source_provider": imported.metadata.get("provider"),
                    "source_bundle_metadata": imported.metadata,
                    "source_auxiliary_arrays_not_exported": auxiliary_summary,
                    "matrix_format": matrix_format,
                    "hamiltonian_file": output.name,
                    "overlap_file": (
                        None if overlap_output is None else Path(overlap_output).name
                    ),
                    "note": (
                        "This sidecar preserves JSON provenance only. Source-model snapshots "
                        "and auxiliary numeric arrays remain in the original .qalc bundle."
                    ),
                }
            }
            metadata_stage.write_text(
                json.dumps(metadata_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )

        # Each destination is replaced atomically from its staged sibling. A
        # group of multiple files is not a single filesystem transaction.
        for staged_path, destination in staged:
            os.replace(staged_path, destination)
    finally:
        for staged_path, _ in staged:
            try:
                staged_path.unlink(missing_ok=True)
            except OSError:
                pass

    report = {
        "status": "exported",
        "bundle": str(args.bundle),
        "matrix_format": matrix_format,
        "hamiltonian_file": str(output),
        "overlap_file": None if overlap_output is None else str(overlap_output),
        "metadata_file": None if metadata_output is None else str(metadata_output),
        "source_provider": imported.metadata.get("provider"),
        "dimension": imported.hamiltonian.dimension,
        "generalized_eigenproblem": overlap is not None,
        "auxiliary_arrays_not_exported": auxiliary_summary,
    }
    _write_json(report, Path("-"))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "engines":
        try:
            return _engines_command(args)
        except Exception as exc:
            sys.stderr.write(f"QALC engine registry error: {exc}\n")
            return 2
    if args.command == "engine":
        try:
            if args.engine_action == "info":
                return _engine_info_command(args)
            if args.engine_action == "run":
                return _engine_run_command(args)
            parser.error("an engine action is required")
        except Exception as exc:
            sys.stderr.write(f"QALC engine error: {exc}\n")
            return 2
    if args.command == "experiment":
        try:
            if args.experiment_action == "run":
                return _experiment_run_command(args)
            if args.experiment_action == "ingest-artifacts":
                return _experiment_ingest_artifacts_command(args)
            parser.error("an experiment action is required")
        except Exception as exc:
            sys.stderr.write(f"QALC experiment error: {exc}\n")
            return 2
    if args.command == "workflow":
        try:
            if args.workflow_action == "run":
                return _workflow_run_command(args)
            parser.error("a workflow action is required")
        except Exception as exc:
            sys.stderr.write(f"QALC workflow error: {exc}\\n")
            return 2
    if args.command == "project":
        try:
            if args.project_action == "init":
                return _project_init_command(args)
            if args.project_action == "run":
                return _project_run_command(args)
            if args.project_action == "add-experiment":
                return _project_add_experiment_command(args)
            if args.project_action == "run-workflow":
                return _project_run_workflow_command(args)
            if args.project_action == "add-workflow":
                return _project_add_workflow_command(args)
            if args.project_action == "list-workflows":
                return _project_list_workflows_command(args)
            if args.project_action == "run-workflow":
                return _project_run_workflow_command(args)
            if args.project_action == "add-workflow":
                return _project_add_workflow_command(args)
            if args.project_action == "list-workflows":
                return _project_list_workflows_command(args)
            if args.project_action == "list":
                return _project_list_command(args)
            if args.project_action == "verify":
                return _project_verify_command(args)
            parser.error("a project action is required")
        except Exception as exc:
            sys.stderr.write(f"QALC project error: {exc}\\n")
            return 2
    if args.command == "artifact":
        try:
            if args.artifact_action == "validate":
                return _artifact_validate_command(args)
            if args.artifact_action == "extract-superatom-radial":
                return _artifact_extract_superatom_radial_command(args)
            if args.artifact_action == "extract-qalc-core-validation":
                return _artifact_extract_qalc_core_validation_command(args)
            if args.artifact_action == "extract-qalc-core-wavefunction":
                return _artifact_extract_qalc_core_wavefunction_command(args)
            if args.artifact_action == "extract-qalc-core-hamiltonian":
                return _artifact_extract_qalc_core_hamiltonian_command(args)
            if args.artifact_action == "diagonalize":
                return _artifact_diagonalize_command(args)
            if args.artifact_action == "put":
                return _artifact_store_put_command(args)
            if args.artifact_action == "get":
                return _artifact_store_get_command(args)
            if args.artifact_action == "list":
                return _artifact_store_list_command(args)
            if args.artifact_action == "verify":
                return _artifact_store_verify_command(args)
            parser.error("an artifact action is required")
        except Exception as exc:
            sys.stderr.write(f"QALC artifact error: {exc}\n")
            return 2
    if args.command == "models":
        if args.json:
            _write_json(list(MODEL_CATALOG), Path("-"))
        else:
            for item in MODEL_CATALOG:
                sys.stdout.write(f'{item["name"]}\n  {item["description"]}\n')
        return 0
    if args.command == "run":
        return _run_command(args)
    if args.command == "serve":
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
        return _serve_command(args)
    if args.command == "import":
        try:
            return _import_command(args)
        except Exception as exc:
            sys.stderr.write(f"QALC import error: {exc}\n")
            return 2
    if args.command == "inspect":
        try:
            return _inspect_command(args)
        except Exception as exc:
            sys.stderr.write(f"QALC inspection error: {exc}\n")
            return 2
    if args.command == "evaluate":
        try:
            return _evaluate_command(args)
        except Exception as exc:
            sys.stderr.write(f"QALC evaluation error: {exc}\n")
            return 2
    if args.command == "export":
        try:
            return _export_command(args)
        except Exception as exc:
            sys.stderr.write(f"QALC export error: {exc}\n")
            return 2

    parser.error("a command is required")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
