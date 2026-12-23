"""Dispatch requests to the registered QALC physics engines."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .registry import EngineError, canonical_engine_id


def superatom_dependency_status() -> dict[str, Any]:
    """Report whether the vendored Superatom engine's declared dependencies are met."""
    import numpy
    import scipy
    from packaging.specifiers import SpecifierSet
    from packaging.version import InvalidVersion

    numpy_version = str(numpy.__version__)
    scipy_version = str(scipy.__version__)
    try:
        numpy_ok = SpecifierSet(">=1.26,<3").contains(
            numpy_version, prereleases=False
        )
    except InvalidVersion:
        numpy_ok = False
    try:
        scipy_ok = SpecifierSet(">=1.11,<2").contains(
            scipy_version, prereleases=False
        )
    except InvalidVersion:
        scipy_ok = False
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


def run_engine_in_workflow(engine_id: str, config: Mapping[str, Any]) -> dict[str, Any]:
    """Run one workflow task with engine-specific scheduling semantics.

    Furqan workflow tasks wait for the same process-wide execution slot used
    by direct calls. Direct calls remain non-blocking and fail clearly when
    that slot is occupied.
    """
    key = canonical_engine_id(engine_id)
    if key == "furqan":
        from .furqan_adapter import run_furqan

        return run_furqan(config, wait_for_slot=True)
    return run_engine(key, config)
