"""Unified engine registry and dispatch for QALC."""

from .registry import EngineError, get_engine_info, list_engines
from .runner import run_engine, superatom_dependencies_available, superatom_dependency_status

__all__ = [
    "EngineError",
    "get_engine_info",
    "list_engines",
    "run_engine",
    "superatom_dependencies_available",
    "superatom_dependency_status",
]
