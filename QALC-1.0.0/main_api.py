"""QALC Stage 7 API.

Units: hbar = 1, energy in eV, and lengths in lattice units.
Time is measured in the reciprocal-energy unit implied by hbar = 1.
The API never silently normalizes an input state and never emits NaN/Inf JSON.
"""

from __future__ import annotations

import json
import math
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from clusters import build_mackay_icosahedron, build_peierls_hamiltonian
from qalc_core import Orchestrator, Sentinel, SentinelConfig
from solvers import CayleyTightBindingSolver, periodic_chain_system
from surface_topology import (
    analyze_surface_texture,
    build_icosahedral_surface,
    occupied_texture_spinors,
    texture_d_vectors,
    build_projected_surface_hamiltonian,
)


BoundedInitialValue = Annotated[float, Field(ge=-1.0e6, le=1.0e6, allow_inf_nan=False)]


class SimulationRequest(BaseModel):
    """Validated finite-system simulation request."""

    model_config = ConfigDict(extra="forbid")

    model: Literal["periodic_chain", "mackay_peierls", "surface_texture"] = "periodic_chain"
    steps: int = Field(default=100, ge=1, le=10_000)
    dt: FiniteFloat = Field(default=0.05, gt=0.0, le=1.0)
    hopping_eV: FiniteFloat = Field(default=0.1, gt=0.0, le=10.0)
    onsite_eV: FiniteFloat = Field(default=0.0, ge=-100.0, le=100.0)
    n_sites: int = Field(default=16, ge=4, le=256)
    lattice_spacing: FiniteFloat = Field(default=1.0, gt=0.0, le=100.0)
    order: int = Field(default=1, ge=1, le=3)
    flux_density: FiniteFloat = Field(default=0.0, ge=-10.0, le=10.0)
    mass_offset: FiniteFloat = Field(default=0.0, ge=-5.0, le=5.0)
    exchange_eV: FiniteFloat = Field(default=30.0, gt=0.0, le=500.0)
    norm_tolerance: FiniteFloat = Field(default=1.0e-10, gt=0.0, le=1.0)
    relative_energy_tolerance: FiniteFloat = Field(default=1.0e-8, gt=0.0, le=1.0)
    initial_state_real: list[BoundedInitialValue] | None = None
    initial_state_imag: list[BoundedInitialValue] | None = None

    @model_validator(mode="after")
    def validate_initial_state_pair(self) -> "SimulationRequest":
        if (self.initial_state_real is None) != (self.initial_state_imag is None):
            raise ValueError(
                "initial_state_real and initial_state_imag must be supplied together"
            )
        if self.initial_state_real is not None:
            if len(self.initial_state_real) != len(self.initial_state_imag or []):
                raise ValueError("initial-state real and imaginary arrays must have equal lengths")
        return self


def _default_initial_state(dimension: int, model: str) -> np.ndarray:
    """Create a deterministic localized state and normalize it exactly once."""
    if dimension < 1:
        raise ValueError("Hamiltonian dimension must be positive")
    # A Gaussian wave packet provides a nonstationary, reproducible initial condition.
    coordinate = np.arange(dimension, dtype=np.float64)
    center = 0.25 * float(max(dimension - 1, 1))
    width = max(1.0, 0.12 * float(dimension))
    amplitudes = np.exp(-0.5 * ((coordinate - center) / width) ** 2).astype(np.complex128)
    # The norm is the probability inner product <psi|psi>; this is a deliberate initial-state construction.
    norm = float(np.real(np.vdot(amplitudes, amplitudes)))
    if not math.isfinite(norm) or norm <= 0.0:
        raise FloatingPointError("could not construct a finite normalized initial state")
    return amplitudes / math.sqrt(norm)


def _make_model(request: SimulationRequest) -> tuple[Any, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Construct a validated Hamiltonian without exposing solver internals."""
    topology: dict[str, Any]
    metadata: dict[str, Any]

    if request.model == "periodic_chain":
        system = periodic_chain_system(
            n_sites=request.n_sites,
            hopping=request.hopping_eV,
            lattice_spacing=request.lattice_spacing,
            onsite=request.onsite_eV,
        )
        # A one-dimensional ring has no two-dimensional invariant among QALC's current diagnostics.
        topology = {
            "status": "UNDEFINED",
            "reason": "The selected model is one-dimensional; the implemented Stage 4 diagnostics are two-dimensional.",
        }
        metadata = {
            "model": "periodic nearest-neighbor chain",
            "dimension": 1,
            "n_sites": int(request.n_sites),
            "hopping_eV": float(request.hopping_eV),
            "lattice_spacing": float(request.lattice_spacing),
            "onsite_eV": float(request.onsite_eV),
        }
        return system.H, _default_initial_state(system.H.shape[0], request.model), metadata, topology

    if request.model == "mackay_peierls":
        cluster = build_mackay_icosahedron(request.order)
        hamiltonian = build_peierls_hamiltonian(
            cluster,
            hopping=request.hopping_eV,
            flux_density=request.flux_density,
            onsite_energy=request.onsite_eV,
        )
        # The finite Mackay Peierls graph is a three-dimensional finite geometry, not a periodic 2D Chern system.
        topology = {
            "status": "UNDEFINED",
            "reason": (
                "The full finite 3D Mackay graph has no periodic 2D Brillouin torus. "
                "The Stage 4 Bott, local Chern marker, and 2D spectral localizer are not applied to this 3D model."
            ),
        }
        metadata = {
            "model": "finite Mackay icosahedron with orbital Peierls field",
            "dimension": 3,
            "order": int(request.order),
            "n_sites": int(cluster.n_sites),
            "n_edges": int(cluster.edges.shape[0]),
            "flux_density_rad_per_lattice_area": float(request.flux_density),
            "hopping_eV": float(request.hopping_eV),
            "geometry_relaxed": False,
        }
        return hamiltonian, _default_initial_state(cluster.n_sites, request.model), metadata, topology

    if request.model == "surface_texture":
        surface = build_icosahedral_surface(request.order)
        d_vectors = texture_d_vectors(surface, request.mass_offset)
        texture_report = analyze_surface_texture(
            surface,
            request.mass_offset,
            exchange=request.exchange_eV,
            hopping=request.hopping_eV,
        )
        if texture_report.get("status") != "DEFINED":
            raise ValueError(
                "surface texture is physically undefined because the local exchange gap closes; "
                "choose a mass_offset away from the critical value"
            )
        # The local lower-exchange spinor defines the adiabatic surface sector used for this simulation.
        spinors = occupied_texture_spinors(d_vectors)[0]
        hamiltonian = build_projected_surface_hamiltonian(
            surface,
            spinors,
            d_vectors,
            hopping=request.hopping_eV,
            exchange=request.exchange_eV,
        )
        topology = {
            "status": "DEFINED",
            "invariant": "first Chern number of the real-space occupied spinor line bundle",
            "chern_number": int(texture_report["chern_number"]),
            "minimum_local_exchange_gap_eV": float(texture_report["minimum_local_exchange_gap_eV"]),
            "scope_warning": (
                "This is an outer-surface spin-texture line-bundle invariant, "
                "not the occupied-band Chern number of the full 3D Mackay cluster."
            ),
        }
        metadata = {
            "model": "adiabatically projected spin-texture hopping on the closed Mackay outer surface",
            "dimension": 2,
            "mackay_order": int(request.order),
            "surface_sites": int(surface.n_sites),
            "surface_faces": int(surface.n_faces),
            "mass_offset": float(request.mass_offset),
            "exchange_eV": float(request.exchange_eV),
            "hopping_eV": float(request.hopping_eV),
        }
        return hamiltonian, _default_initial_state(surface.n_sites, request.model), metadata, topology

    raise ValueError(f"unsupported model: {request.model}")


app = FastAPI(
    title="QALC — Quantum Ab-Initio Lattice Calculator",
    version="2.0.0",
    description=(
        "Finite, non-periodic quantum simulation API. Units: hbar=1, energy=eV, lengths=lattice units. "
        "Topological outputs state their domain of validity explicitly."
    ),
)


@app.exception_handler(RequestValidationError)
async def safe_validation_error_handler(_request: Any, exc: RequestValidationError) -> JSONResponse:
    """Return sanitized 422 details without echoing NaN/Inf request values."""
    sanitized = []
    for error in exc.errors():
        sanitized.append({
            "type": str(error.get("type", "validation_error")),
            "loc": [str(part) for part in error.get("loc", ())],
            "msg": str(error.get("msg", "Request validation failed.")),
        })
    return JSONResponse(status_code=422, content={"detail": sanitized})


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service health and the declared unit convention."""
    return {
        "status": "ok",
        "service": "QALC",
        "version": app.version,
        "units": {"hbar": 1, "energy": "eV", "length": "lattice units", "time": "eV^-1"},
        "available_models": ["periodic_chain", "mackay_peierls", "surface_texture"],
    }


@app.post("/simulate")
def simulate(request: SimulationRequest) -> dict[str, Any]:
    """Run a finite quantum simulation and return a strict-JSON result."""
    try:
        hamiltonian, default_state, metadata, topology = _make_model(request)
        if request.initial_state_real is None:
            initial_state = default_state
        else:
            expected_dimension = int(hamiltonian.shape[0])
            if len(request.initial_state_real) != expected_dimension:
                raise ValueError(
                    f"initial state length {len(request.initial_state_real)} does not match "
                    f"Hamiltonian dimension {expected_dimension}"
                )
            initial_state = np.asarray(request.initial_state_real, dtype=np.float64) + 1j * np.asarray(
                request.initial_state_imag, dtype=np.float64
            )

        # The solver retains the supplied amplitudes; a very permissive constructor check leaves normalization enforcement to the Sentinel.
        solver = CayleyTightBindingSolver(
            hamiltonian,
            initial_state,
            normalization_tolerance=1.0e100,
        )
        orchestrator = Orchestrator(
            solver,
            sentinel=Sentinel(SentinelConfig(
                norm_tolerance=request.norm_tolerance,
                relative_energy_tolerance=request.relative_energy_tolerance,
            )),
            time_independent_hamiltonian=True,
        )
        report = orchestrator.run(dt=request.dt, steps=request.steps)
        if not report.completed:
            # Sentinel halts are physical/numerical failures, returned as HTTP 422 with their exact reason.
            raise HTTPException(
                status_code=422,
                detail={
                    "code": report.halt_code or "simulation_halted",
                    "reason": report.reason or "Simulation halted by a numerical sentinel.",
                    "steps_completed": int(report.steps_completed),
                    "max_residuals": report.max_residuals,
                    "final_state": None,
                },
            )

        report_payload = report.to_dict()
        report_payload.pop("residual_history", None)
        payload = {
            "completed": True,
            "model": request.model,
            "steps_requested": int(request.steps),
            "dt": float(request.dt),
            "total_time": float(request.dt * request.steps),
            "max_residuals": report.max_residuals,
            "final_state": report_payload["final_state"],
            "topology": topology,
            "model_metadata": metadata,
            "solver": {
                "name": "CayleyTightBindingSolver",
                "factorization_count": int(solver.factorization_count),
                "factorization_dt": solver.factorization_dt,
                "characteristic_time_eV_inverse": solver.stability_dt(),
            },
        }
        # Round-trip through strict JSON before returning so NaN and infinity can never leak into an API response.
        return json.loads(json.dumps(payload, allow_nan=False, separators=(",", ":")))

    except HTTPException:
        raise
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "physical_model_invalid", "reason": str(exc)},
        ) from exc


@app.get("/engines")
def engine_catalog() -> dict[str, Any]:
    """Return metadata for every registered first-party physics engine."""
    from qalc_engines import list_engines

    return {"engines": list_engines()}


@app.get("/engines/{engine_id}")
def engine_details(engine_id: str) -> dict[str, Any]:
    """Return the supported model family, operations and runtime state of an engine."""
    from qalc_engines import EngineError, get_engine_info

    try:
        return get_engine_info(engine_id)
    except EngineError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_engine", "reason": str(exc)},
        ) from exc


@app.post("/engines/{engine_id}/run")
def execute_engine_request(
    engine_id: str,
    configuration: dict[str, Any],
) -> dict[str, Any]:
    """Run a registered engine and return the common QALC result envelope."""
    from qalc_engines import EngineError, run_engine
    from qalc_engines.registry import canonical_engine_id

    try:
        canonical_engine_id(engine_id)
    except EngineError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_engine", "reason": str(exc)},
        ) from exc

    try:
        return run_engine(engine_id, configuration)
    except (EngineError, ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "engine_execution_failed", "reason": str(exc)},
        ) from exc


@app.post("/experiments/run")
def execute_experiment_request(configuration: dict[str, Any]) -> dict[str, Any]:
    """Run independent multi-engine tasks as one reproducible experiment."""
    from qalc_engines import EngineError, run_experiment

    try:
        return run_experiment(configuration)
    except (EngineError, ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "experiment_validation_failed", "reason": str(exc)},
        ) from exc



@app.post("/workflows/run")
def execute_research_workflow_request(configuration: dict[str, Any]) -> dict[str, Any]:
    """Run a dependency-aware workflow with explicit typed-artifact references."""
    from qalc_engines import EngineError, run_research_workflow

    try:
        return run_research_workflow(configuration)
    except (EngineError, ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "workflow_validation_failed", "reason": str(exc)},
        ) from exc


@app.post("/artifacts/validate")
def validate_scientific_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    """Validate one typed scientific artifact and return its stable fingerprint."""
    from qalc_engines import ArtifactValidationError, artifact_sha256, validate_artifact

    try:
        normalized = validate_artifact(artifact)
        digest = artifact_sha256(normalized)
    except ArtifactValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "artifact_validation_failed", "reason": str(exc)},
        ) from exc

    return {
        "status": "valid",
        "schema": normalized["schema"],
        "schema_version": normalized["schema_version"],
        "artifact_id": normalized["artifact_id"],
        "artifact_type": normalized["artifact_type"],
        "artifact_sha256": digest,
    }


@app.post("/artifacts/extract/superatom-radial-eigensystem")
def extract_superatom_radial_artifact(configuration: dict[str, Any]) -> dict[str, Any]:
    """Extract one supported Superatom radial eigensystem into a typed artifact."""
    from qalc_engines import (
        ArtifactValidationError,
        artifact_sha256,
        extract_superatom_radial_eigensystem,
    )

    allowed = {"engine_run_result", "calculation_id", "artifact_id"}
    unknown = sorted(set(configuration) - allowed)
    if unknown:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "artifact_extraction_failed",
                "reason": f"unsupported request fields: {', '.join(unknown)}",
            },
        )
    try:
        calculation_id = configuration.get("calculation_id")
        if not isinstance(calculation_id, str) or not calculation_id.strip():
            raise ArtifactValidationError("calculation_id must be a non-empty string")
        artifact = extract_superatom_radial_eigensystem(
            configuration.get("engine_run_result"),
            calculation_id,
            artifact_id=configuration.get("artifact_id"),
        )
    except ArtifactValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "artifact_extraction_failed", "reason": str(exc)},
        ) from exc

    return {
        "artifact": artifact,
        "artifact_sha256": artifact_sha256(artifact),
    }


@app.post("/artifacts/extract/qalc-core-validation")
def extract_qalc_core_validation_artifact(engine_run_result: dict[str, Any]) -> dict[str, Any]:
    """Extract a scoped validation report from a completed QALC Core run."""
    from qalc_engines import artifact_sha256, extract_qalc_core_validation_report
    from qalc_engines import ArtifactValidationError

    try:
        artifact = extract_qalc_core_validation_report(engine_run_result)
    except ArtifactValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "artifact_extraction_failed", "reason": str(exc)},
        ) from exc

    return {
        "artifact": artifact,
        "artifact_sha256": artifact_sha256(artifact),
    }


@app.post("/artifacts/extract/qalc-core-wavefunction-state")
def extract_qalc_core_wavefunction_artifact(engine_run_result: dict[str, Any]) -> dict[str, Any]:
    """Extract the final periodic-chain wavefunction from a QALC Core result."""
    from qalc_engines import (
        ArtifactValidationError,
        artifact_sha256,
        extract_qalc_core_wavefunction_state,
    )

    try:
        artifact = extract_qalc_core_wavefunction_state(engine_run_result)
    except ArtifactValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "artifact_extraction_failed", "reason": str(exc)},
        ) from exc
    return {"artifact": artifact, "artifact_sha256": artifact_sha256(artifact)}


@app.post("/artifacts/extract/qalc-core-hamiltonian")
def extract_qalc_core_hamiltonian_artifact(engine_run_result: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the periodic-chain Hamiltonian from the hashed QALC Core input."""
    from qalc_engines import (
        ArtifactValidationError,
        artifact_sha256,
        extract_qalc_core_hamiltonian_matrix,
    )

    try:
        artifact = extract_qalc_core_hamiltonian_matrix(engine_run_result)
    except ArtifactValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "artifact_extraction_failed", "reason": str(exc)},
        ) from exc
    return {"artifact": artifact, "artifact_sha256": artifact_sha256(artifact)}


@app.post("/artifacts/analyze/diagonalize")
def diagonalize_hamiltonian_artifact(configuration: dict[str, Any]) -> dict[str, Any]:
    """Produce a validated spectrum and eigensystem from a Hermitian H artifact."""
    from qalc_engines import (
        ArtifactValidationError,
        artifact_sha256,
        diagonalize_hermitian_hamiltonian_artifact,
    )

    unknown = sorted(set(configuration) - {"hamiltonian_artifact", "tolerance"})
    if unknown:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "artifact_analysis_failed",
                "reason": f"unsupported request fields: {', '.join(unknown)}",
            },
        )
    if "hamiltonian_artifact" not in configuration:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "artifact_analysis_failed",
                "reason": "hamiltonian_artifact is required",
            },
        )
    try:
        spectrum, eigensystem = diagonalize_hermitian_hamiltonian_artifact(
            configuration["hamiltonian_artifact"],
            tolerance=configuration.get("tolerance", 1e-10),
        )
    except ArtifactValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "artifact_analysis_failed", "reason": str(exc)},
        ) from exc
    return {
        "spectrum": spectrum,
        "spectrum_sha256": artifact_sha256(spectrum),
        "eigensystem": eigensystem,
        "eigensystem_sha256": artifact_sha256(eigensystem),
    }


__all__ = ["SimulationRequest", "app", "health", "simulate", "engine_catalog", "engine_details", "execute_engine_request", "execute_experiment_request", "validate_scientific_artifact", "extract_superatom_radial_artifact", "extract_qalc_core_validation_artifact", "extract_qalc_core_wavefunction_artifact", "extract_qalc_core_hamiltonian_artifact", "diagonalize_hamiltonian_artifact", "execute_research_workflow_request"]
