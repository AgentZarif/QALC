"""Vendored Furqan PDE solvers under QALC's engine interface."""

from .engine import (
    DEFAULT_REL_TOL,
    MAX_EXPERIMENT_STEPS,
    MAX_GRID_DIMENSION,
    ExperimentReport,
    FurqanOrchestrator,
    NavierStokesSolver,
    PhysicsSolver,
    ReactionDiffusionSolver,
    SimulationState,
    SymbolicVerifier,
)

__all__ = [
    "DEFAULT_REL_TOL",
    "MAX_EXPERIMENT_STEPS",
    "MAX_GRID_DIMENSION",
    "ExperimentReport",
    "FurqanOrchestrator",
    "NavierStokesSolver",
    "PhysicsSolver",
    "ReactionDiffusionSolver",
    "SimulationState",
    "SymbolicVerifier",
]
