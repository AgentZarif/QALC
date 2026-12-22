"""Stable metadata for QALC's first-party physics engines."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


class EngineError(ValueError):
    """Raised for an unknown or unsupported engine operation."""


_ENGINE_INFO: dict[str, dict[str, Any]] = {
    "qalc-core": {
        "id": "qalc-core",
        "name": "QALC Core",
        "kind": "native",
        "model_families": [
            "finite tight-binding and graph Hamiltonians",
            "BdG and superconducting model Hamiltonians",
            "external Wannier90, PythTB and Kwant models",
            "generic dense/sparse Hermitian H/S matrix models",
        ],
        "operations": ["simulate"],
        "cli_commands": ["models", "run", "import", "inspect", "evaluate", "export"],
        "common_engine_run": True,
        "run_config_schema": "main_api.SimulationRequest",
        "entrypoint": "qalc engine run qalc-core",
        "scientific_scope": (
            "QALC model-Hamiltonian calculations; not self-consistent DFT or Hartree-Fock."
        ),
    },
    "furqan": {
        "id": "furqan",
        "name": "Furqan PDE Engine",
        "kind": "vendored-upstream",
        "distribution": "qalc-research-prototype",
        "upstream_version": "1.2.0",
        "model_families": [
            "periodic incompressible two-dimensional Navier-Stokes",
            "periodic Gray-Scott reaction-diffusion",
        ],
        "operations": ["simulate"],
        "common_engine_run": True,
        "run_config_schema": "qalc_engines.furqan_adapter.validate_furqan_configuration",
        "entrypoint": "qalc engine run furqan",
        "scientific_scope": (
            "Research PDE solvers. The Navier-Stokes implementation is Fourier "
            "pseudo-spectral with 2/3 de-aliasing and Leray projection; Gray-Scott "
            "uses explicit positivity-controlled time stepping. Runtime residual "
            "callbacks are not formal proofs of solver correctness or convergence."
        ),
    },
    "superatom-ti": {
        "id": "superatom-ti",
        "name": "Superatom TI Toolkit",
        "kind": "vendored-first-party",
        "distribution": "superatom-ti-toolkit",
        "upstream_version": "0.14.0",
        "model_families": ["continuum spherical hard-wall topological insulator"],
        "operations": [
            "residual",
            "zero_modes",
            "spectrum",
            "fd_spectrum",
            "fd_eigensystem",
            "convergence",
            "compare",
            "stability",
            "contour_count",
        ],
        "common_engine_run": True,
        "entrypoint": "qalc engine run superatom-ti",
        "optional_extra": "superatom",
        "requirements": ["numpy>=1.26,<3", "scipy>=1.11,<2"],
        "scientific_scope": (
            "Continuum spherical hard-wall TI solver. Candidate scans are not "
            "certified root counts; finite-difference spectra require grid-convergence checks."
        ),
    },
}


_ALIASES = {
    "qalc": "qalc-core",
    "core": "qalc-core",
    "furqan-universal": "furqan",
    "superatom": "superatom-ti",
    "superatom-ti-toolkit": "superatom-ti",
}


def canonical_engine_id(engine_id: str) -> str:
    """Return a canonical engine identifier or raise a clear error."""
    if not isinstance(engine_id, str) or not engine_id.strip():
        raise EngineError("engine id must be a non-empty string")
    key = engine_id.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _ENGINE_INFO:
        known = ", ".join(sorted(_ENGINE_INFO))
        raise EngineError(f"unknown engine {engine_id!r}; available engines: {known}")
    return key


def list_engines() -> list[dict[str, Any]]:
    """Return JSON-compatible metadata for all registered first-party engines."""
    return [deepcopy(_ENGINE_INFO[key]) for key in sorted(_ENGINE_INFO)]


def get_engine_info(engine_id: str) -> dict[str, Any]:
    """Return metadata for one engine, including live dependency availability."""
    key = canonical_engine_id(engine_id)
    result = deepcopy(_ENGINE_INFO[key])
    if key == "superatom-ti":
        from .runner import superatom_dependency_status
        from .superatom_adapter import superatom_resource_policy

        result["runtime"] = superatom_dependency_status()
        result["runtime"]["resource_policy"] = superatom_resource_policy()
    elif key == "furqan":
        from .furqan_adapter import furqan_runtime_status

        result["runtime"] = furqan_runtime_status()
    else:
        result["runtime"] = {"available": True, "requirements": []}
    return result
