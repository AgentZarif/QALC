"""Dispatch requests to the registered QALC physics engines."""

from __future__ import annotations

from collections.abc import Mapping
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
    numpy_ok = release_tuple(numpy_version) >= (1, 26, 0)
    scipy_ok = release_tuple(scipy_version) >= (1, 11, 0)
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
        raise EngineError(
            "QALC Core uses its established qalc run/import/inspect/evaluate/export "
            "commands; the common engine-run interface is currently for superatom-ti."
        )
    if key == "superatom-ti":
        from .superatom_adapter import run_superatom

        return run_superatom(config)
    raise EngineError(f"engine {key!r} has no registered run adapter")
