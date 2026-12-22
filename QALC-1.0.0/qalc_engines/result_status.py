"""Shared interpretation of native engine execution status.

Only explicit failure signals are interpreted here. A missing status field in
older engine envelopes remains backward compatible; a native report that
explicitly says completed=false is never treated as a successful task.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def native_execution_halt_message(envelope: Mapping[str, Any]) -> str | None:
    """Return a bounded reason when an engine envelope reports an incomplete run."""
    if not isinstance(envelope, Mapping):
        return "engine returned a non-object result envelope"

    status = envelope.get("execution_status")
    if status == "halted" or status == "failed":
        reason = envelope.get("halted_reason")
        return str(reason)[:2000] if reason else f"engine reported execution_status={status!r}"

    if envelope.get("completed") is False:
        reason = envelope.get("halted_reason") or envelope.get("reason")
        return str(reason)[:2000] if reason else "engine result completed=false"

    native_result = envelope.get("native_result")
    if isinstance(native_result, Mapping):
        report = native_result.get("report")
        if isinstance(report, Mapping) and report.get("completed") is False:
            reason = report.get("halted_reason") or report.get("reason")
            return str(reason)[:2000] if reason else "native engine report completed=false"
        if native_result.get("completed") is False:
            reason = native_result.get("halted_reason") or native_result.get("reason")
            return str(reason)[:2000] if reason else "native result completed=false"

    return None
