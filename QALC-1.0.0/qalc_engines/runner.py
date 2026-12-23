"""Dispatch requests to the registered QALC physics engines."""

from __future__ import annotations

from collections.abc import Mapping
import threading
from typing import Any

from .registry import EngineError, canonical_engine_id


def superatom_dependency_status() -> dict[str, Any]:
    """Report whether the vendored Superatom engine's declared dependencies are met."""
    import re
    import numpy
    import scipy

    def release_tuple(value: str) -> tuple[int, int, int]:
        parts = re.findall(r"\d+", value)
        numbers = [int(part) for part in parts[:3]]
        return tuple((numbers + [0, 0, 0])[:3])

    numpy_version = str(numpy.__version__)
    scipy_version = str(scipy.__version__)
    numpy_release = release_tuple(numpy_version)
    scipy_release = release_tuple(scipy_version)
    numpy_ok = (1, 26, 0) <= numpy_release < (3, 0, 0)
    scipy_ok = (1, 11, 0) <= scipy_release < (2, 0, 0)
    missing = []
    if not numpy_ok:
        missing.append("numpy>=1.26,<3")
    if not scipy_ok:
        missing.append("scipy>=1.11,<2")
    return {
        "available": not missing,
        "numpy_version": numpy_version,
        "scipy_version": scipy_version,
        "requirements": ["numpy>=1.26,<3", "scipy>=1.11,<2"],
        "missing_requirements": missing,
        "install_hint": None if not missing else "python -m pip install 'qalc[superatom]'",
    }


def superatom_dependencies_available() -> bool:
    """Whether installed NumPy/SciPy meet the upstream Superatom support floor."""
    return bool(superatom_dependency_status()["available"])


def run_engine(engine_id: str, config: Mapping[str, Any]) -> dict[str, Any]:
    """Run an engine through the common QALC JSON-result interface."""
    key = canonical_engine_id(engine_id)
    if key == "qalc-core":
        from .qalc_core_adapter import run_qalc_core

        return run_qalc_core(config)
    if key == "furqan":
        from .furqan_adapter import run_furqan

        return run_furqan(config)
    if key == "superatom-ti":
        from .superatom_adapter import run_superatom

        return run_superatom(config)
    raise EngineError(f"engine {key!r} has no registered run adapter")


# Furqan's native adapter rejects simultaneous direct calls. QALC-managed
# workflow schedulers serialize their own Furqan tasks instead of turning a
# valid multi-task workflow into avoidable "engine busy" failures.
_WORKFLOW_ENGINE_LOCKS: dict[str, threading.Lock] = {
    "furqan": threading.Lock(),
}


def run_engine_in_workflow(engine_id: str, config: Mapping[str, Any]) -> dict[str, Any]:
    """Run one workflow task while respecting engine-specific concurrency policy."""
    key = canonical_engine_id(engine_id)
    lock = _WORKFLOW_ENGINE_LOCKS.get(key)
    if lock is None:
        return run_engine(key, config)
    with lock:
        return run_engine(key, config)
