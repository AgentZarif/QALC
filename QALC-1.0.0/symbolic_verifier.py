"""QALC Stage 1 symbolic-law compiler and residual auditor.

The verifier is intentionally solver-independent.  It accepts only a mapping
of names to SymPy expressions and a mapping of symbol names to numeric values.
All numerical inputs use the QALC unit convention: hbar = 1 and energy in eV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import sympy as sp


class VerificationError(RuntimeError):
    """Raised when a symbolic law cannot be evaluated as a finite residual."""


@dataclass(frozen=True)
class CompiledLaw:
    name: str
    expression: sp.Expr
    symbols: tuple[sp.Symbol, ...]
    function: Any


class SymbolicVerifier:
    """Compile each symbolic law once and track its largest residual."""

    def __init__(self, laws: Mapping[str, sp.Expr]) -> None:
        if not isinstance(laws, Mapping):
            raise TypeError("laws must be a mapping of names to SymPy expressions")
        if not laws:
            raise ValueError("at least one symbolic law is required for verification")
        self._compiled: dict[str, CompiledLaw] = {}
        self._max_residuals: dict[str, float] = {}
        self._evaluation_count = 0

        for name, expression in laws.items():
            if not isinstance(name, str) or not name:
                raise ValueError("each symbolic law must have a non-empty string name")
            if not isinstance(expression, sp.Expr):
                raise TypeError(f"law '{name}' is not a SymPy expression")
            # Sorting symbols makes the lambdified function's argument order deterministic.
            symbols = tuple(sorted(expression.free_symbols, key=lambda item: item.name))
            # Lambdify translates the symbolic identity into a numerical evaluator exactly once.
            function = sp.lambdify(symbols, expression, modules="numpy", cse=True)
            self._compiled[name] = CompiledLaw(
                name=name,
                expression=expression,
                symbols=symbols,
                function=function,
            )
            self._max_residuals[name] = 0.0

    @property
    def compiled_law_count(self) -> int:
        """Number of laws compiled during construction."""
        return len(self._compiled)

    @property
    def evaluation_count(self) -> int:
        """Number of successful per-step audit passes."""
        return self._evaluation_count

    @property
    def max_residuals(self) -> dict[str, float]:
        """Return a copy of the largest absolute residual seen for each law."""
        return dict(self._max_residuals)

    def evaluate(self, values: Mapping[str, Any]) -> dict[str, float]:
        """Evaluate every compiled law and update its maximum absolute residual."""
        if not isinstance(values, Mapping):
            raise TypeError("values must map symbolic variable names to numeric values")

        residuals: dict[str, float] = {}
        for name, law in self._compiled.items():
            missing = [symbol.name for symbol in law.symbols if symbol.name not in values]
            if missing:
                raise VerificationError(
                    f"law '{name}' is missing values for symbols: {', '.join(missing)}"
                )
            arguments = [values[symbol.name] for symbol in law.symbols]
            try:
                raw_residual = law.function(*arguments)
                residual_array = np.asarray(raw_residual)
            except Exception as exc:
                raise VerificationError(f"law '{name}' evaluation failed: {exc}") from exc

            if residual_array.size == 0 or not bool(np.all(np.isfinite(residual_array))):
                raise VerificationError(f"law '{name}' produced an empty or non-finite residual")
            # The audit metric is the largest absolute residual produced by this law at this step.
            residual = float(np.max(np.abs(residual_array)))
            if not np.isfinite(residual):
                raise VerificationError(f"law '{name}' produced a non-finite residual")
            residuals[name] = residual
            # Preserve the largest residual observed so far for this physical law.
            self._max_residuals[name] = max(self._max_residuals[name], residual)

        # Record one completed audit pass across the requested conservation laws.
        self._evaluation_count += 1
        return residuals
