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
import sys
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
        version="QALC 1.0.0",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    models = commands.add_parser("models", help="list the built-in simulation models")
    models.add_argument(
        "--json",
        action="store_true",
        help="print the model catalogue as JSON",
    )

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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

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

    parser.error("a command is required")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
