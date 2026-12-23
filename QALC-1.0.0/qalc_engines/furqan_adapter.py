"""QALC adapter for the Furqan PDE simulation engine.

Furqan's native numerical methods and report remain intact. This module adds
strict input validation, bounded resource policy, and the common QALC result
envelope; it does not turn residual checks into formal certification.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
import threading
from typing import Any

from .registry import EngineError

QALC_ENGINE_RESULT_SCHEMA = "qalc.engine-run-result"
QALC_ENGINE_RESULT_SCHEMA_VERSION = 1
FURQAN_VERSION = "1.2.0"
FURQAN_UPSTREAM_REPOSITORY = "https://github.com/AgentZarif/ProjectFurqan"
FURQAN_UPSTREAM_BRANCH = "fix/furqan-hardening-2026-12-04"
FURQAN_UPSTREAM_COMMIT = "6dbd464675f63a57811630fbf9a7c7caa48ba8b8"

# Adapter-level limits are intentionally stricter than some direct-library
# limits. They bound accidental resource use through QALC's API/CLI boundary.
_MAX_GRID_DIMENSION = 512
_MAX_GRID_CELLS = 512 * 512
_MAX_TOTAL_TIME = 100.0
_MAX_TARGET_DT = 1.0
_MAX_STEPS = 100_000
_DEFAULT_STEPS = 10_000
_MAX_CELL_STEPS = 50_000_000
_FURQAN_EXECUTION_LOCK = threading.Lock()
_PARAM_LIMITS = {
    "nu": 100.0,
    "F": 1.0,
    "k": 1.0,
    "Du": 10.0,
    "Dv": 10.0,
}


def _finite_number(name: str, value: Any, *, upper: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EngineError(f"{name} must be a finite JSON number.")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise EngineError(f"{name} must be a finite JSON number.") from exc
    if not math.isfinite(result) or result <= 0.0 or result > upper:
        raise EngineError(f"{name} must be finite and in the interval (0, {upper}].")
    return result


def _positive_integer(name: str, value: Any, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EngineError(f"{name} must be an integer.")
    if value < minimum or value > maximum:
        raise EngineError(f"{name} must be between {minimum} and {maximum}.")
    return value


def validate_furqan_configuration(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a bounded Furqan run configuration."""
    if not isinstance(config, Mapping):
        raise EngineError("Furqan configuration must be a JSON object.")

    raw = dict(config)
    if any(not isinstance(key, str) for key in raw):
        raise EngineError("Furqan configuration keys must be strings.")
    allowed_top = {"solver_name", "params", "total_time", "target_dt", "rel_tol", "max_steps"}
    unknown_top = sorted(set(raw) - allowed_top)
    if unknown_top:
        raise EngineError(f"Unknown Furqan configuration fields: {unknown_top}.")

    required = {"solver_name", "total_time", "target_dt"}
    missing = sorted(required - set(raw))
    if missing:
        raise EngineError(f"Missing required Furqan configuration fields: {missing}.")

    solver_name = raw["solver_name"]
    if not isinstance(solver_name, str) or solver_name not in {
        "navier_stokes", "reaction_diffusion"
    }:
        raise EngineError(
            "solver_name must be 'navier_stokes' or 'reaction_diffusion'."
        )

    params_raw = raw.get("params", {})
    if not isinstance(params_raw, Mapping):
        raise EngineError("params must be a JSON object.")
    params = dict(params_raw)
    if any(not isinstance(key, str) for key in params):
        raise EngineError("Furqan parameter names must be strings.")

    physical_names = {"nu"} if solver_name == "navier_stokes" else {"F", "k", "Du", "Dv"}
    allowed_params = {"nx", "ny", "Lx", "Ly"} | physical_names
    unknown_params = sorted(set(params) - allowed_params)
    if unknown_params:
        raise EngineError(f"Unknown parameters for {solver_name}: {unknown_params}.")

    defaults = {
        "nx": 64,
        "ny": 64,
        "Lx": 2.0 * math.pi if solver_name == "navier_stokes" else 1.0,
        "Ly": 2.0 * math.pi if solver_name == "navier_stokes" else 1.0,
    }
    if solver_name == "navier_stokes":
        defaults["nu"] = 0.01
    else:
        defaults.update({"F": 0.04, "k": 0.06, "Du": 0.16, "Dv": 0.08})

    normalized_params = dict(defaults)
    normalized_params.update(params)
    nx = _positive_integer(
        "params.nx", normalized_params["nx"], minimum=8, maximum=_MAX_GRID_DIMENSION
    )
    ny = _positive_integer(
        "params.ny", normalized_params["ny"], minimum=8, maximum=_MAX_GRID_DIMENSION
    )
    if nx * ny > _MAX_GRID_CELLS:
        raise EngineError(f"Grid cell count exceeds the limit {_MAX_GRID_CELLS}.")

    normalized_params["nx"] = nx
    normalized_params["ny"] = ny
    normalized_params["Lx"] = _finite_number(
        "params.Lx", normalized_params["Lx"], upper=100.0
    )
    normalized_params["Ly"] = _finite_number(
        "params.Ly", normalized_params["Ly"], upper=100.0
    )
    for name in physical_names:
        normalized_params[name] = _finite_number(
            f"params.{name}", normalized_params[name], upper=_PARAM_LIMITS[name]
        )

    total_time = _finite_number(
        "total_time", raw["total_time"], upper=_MAX_TOTAL_TIME
    )
    target_dt = _finite_number(
        "target_dt", raw["target_dt"], upper=_MAX_TARGET_DT
    )
    rel_tol = _finite_number("rel_tol", raw.get("rel_tol", 1.0e-4), upper=1.0)
    max_steps = _positive_integer(
        "max_steps", raw.get("max_steps", _DEFAULT_STEPS),
        minimum=1, maximum=_MAX_STEPS
    )
    estimated_cell_steps = nx * ny * max_steps
    if estimated_cell_steps > _MAX_CELL_STEPS:
        raise EngineError(
            "Requested grid and step budget exceed QALC's Furqan work limit "
            f"({_MAX_CELL_STEPS} cell-steps); reduce the grid or max_steps."
        )

    normalized = {
        "solver_name": solver_name,
        "params": normalized_params,
        "total_time": total_time,
        "target_dt": target_dt,
        "rel_tol": rel_tol,
        "max_steps": max_steps,
    }
    # Strict JSON round-trip rejects unsupported objects and non-standard values.
    try:
        encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)
        normalized = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise EngineError(f"Furqan configuration is not strict JSON: {exc}") from exc
    return normalized


def furqan_runtime_status() -> dict[str, Any]:
    """Return runtime dependency information for the vendored engine."""
    import numpy
    import scipy
    import sympy

    return {
        "available": True,
        "version": FURQAN_VERSION,
        "numpy_version": str(numpy.__version__),
        "scipy_version": str(scipy.__version__),
        "sympy_version": str(sympy.__version__),
        "requirements": ["numpy>=1.24,<3", "scipy>=1.10,<2", "sympy>=1.12,<2"],
        "resource_policy": {
            "max_grid_dimension": _MAX_GRID_DIMENSION,
            "max_grid_cells": _MAX_GRID_CELLS,
            "max_concurrent_runs": 1,
            "max_steps": _MAX_STEPS,
            "default_max_steps": _DEFAULT_STEPS,
            "max_cell_steps": _MAX_CELL_STEPS,
        },
    }


def run_furqan(
    config: Mapping[str, Any],
    *,
    wait_for_slot: bool = False,
) -> dict[str, Any]:
    """Run one native Furqan solver and preserve its report in QALC's envelope.

    Direct calls fail immediately when the process-wide slot is occupied.
    QALC workflow dispatch may wait for that same slot, preventing races with
    both direct requests and other workflow invocations.
    """
    normalized = validate_furqan_configuration(config)
    try:
        from .furqan.engine import (
            FurqanOrchestrator,
            NavierStokesSolver,
            ReactionDiffusionSolver,
        )

        orchestrator = FurqanOrchestrator()
        orchestrator.register_solver("navier_stokes", NavierStokesSolver)
        orchestrator.register_solver("reaction_diffusion", ReactionDiffusionSolver)

        if not _FURQAN_EXECUTION_LOCK.acquire(blocking=wait_for_slot):
            raise EngineError(
                "Furqan is already running in this QALC process; "
                "submit one Furqan simulation at a time."
            )
        try:
            report = orchestrator.run_experiment(
                solver_name=normalized["solver_name"],
                params=normalized["params"],
                total_time=normalized["total_time"],
                target_dt=normalized["target_dt"],
                rel_tol=normalized["rel_tol"],
                max_steps=normalized["max_steps"],
            )
        finally:
            _FURQAN_EXECUTION_LOCK.release()
        native_report = report.to_dict()
        canonical = json.dumps(
            normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        completed = native_report.get("completed") is True
        halted_reason = native_report.get("halted_reason")
        result = {
            "schema": QALC_ENGINE_RESULT_SCHEMA,
            "schema_version": QALC_ENGINE_RESULT_SCHEMA_VERSION,
            "execution_status": "succeeded" if completed else "halted",
            "halted_reason": None if completed else (
                str(halted_reason)[:2000] if halted_reason else "native report completed=false"
            ),
            "engine": {
                "id": "furqan",
                "name": "Furqan PDE Engine",
                "distribution": "qalc-research-prototype",
                "version": FURQAN_VERSION,
                "upstream_repository": FURQAN_UPSTREAM_REPOSITORY,
                "upstream_commit": FURQAN_UPSTREAM_COMMIT,
            },
            "native_result": {
                "schema": "furqan.experiment-report",
                "schema_version": 1,
                "report": native_report,
            },
            "provenance": {
                "configuration_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                "executed_at_utc": datetime.now(timezone.utc).isoformat(),
                "native_schema": "furqan.experiment-report",
                "native_schema_version": 1,
                "input_configuration": normalized,
            },
            "interpretation": {
                "native_report_preserved": True,
                "automatic_unit_conversion_performed": False,
                "numerical_results_automatically_certified": False,
                "residual_callbacks_independently_proved": False,
                "note": (
                    "Furqan's native numerical report and warnings are preserved. "
                    "Residual evaluators are plugin-supplied callbacks; runtime audits "
                    "are not formal proofs of solver correctness, convergence, or stability."
                ),
            },
        }
        json.dumps(result, allow_nan=False)
        return result
    except EngineError:
        raise
    except Exception as exc:
        # Keep plugin failures inside the engine boundary. Do not return an
        # internal traceback or raw exception message through the local API.
        raise EngineError(
            f"Furqan execution failed with {type(exc).__name__}."
        ) from exc
