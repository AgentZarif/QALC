"""Unified engine registry and dispatch for QALC."""

from .registry import EngineError, get_engine_info, list_engines
from .runner import run_engine, superatom_dependencies_available, superatom_dependency_status
from .workflow import run_experiment

__all__ = [
    "EngineError",
    "get_engine_info",
    "list_engines",
    "run_engine",
    "run_experiment",
    "superatom_dependencies_available",
    "superatom_dependency_status",
]
