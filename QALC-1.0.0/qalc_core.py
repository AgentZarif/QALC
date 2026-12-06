"""QALC Stage 1 core.

We use natural units: the reduced Planck constant is set to unity, energy
is measured in eV, and length (where applicable) is measured in lattice
units.  Time therefore uses the inverse-energy unit implied by this choice.
No implicit unit conversions are performed.  Stage 1 contains no random
sampling; every numerical input is supplied explicitly.

The explicit unit convention is hbar = 1.

Stage 1 supplies the public solver contract, immutable state snapshots,
sentinel checks, structured reports, an orchestrator, and an exactly solvable
diagonal-Hamiltonian reference solver.  It does not implement spatial
lattices or topological invariants.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from typing import Any, Callable

import numpy as np
import sympy as sp

from symbolic_verifier import SymbolicVerifier, VerificationError


@dataclass(frozen=True)
class QuantumState:
    """A snapshot of a pure quantum state.

    ``norm`` stores the squared wavefunction magnitude summed over the basis.
    ``energy`` stores the expected energy, and ``energy_variance`` stores the
    second central moment of the energy distribution.  The array is copied and made read-only on construction so
    a recorded state cannot be silently changed by a solver after the fact.
    """

    time: float
    psi: np.ndarray
    norm: float
    energy: float
    energy_variance: float
    is_stable: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A wavefunction is represented as a one-dimensional complex state vector.
        vector = np.asarray(self.psi, dtype=np.complex128).copy()
        if vector.ndim != 1:
            raise ValueError("QuantumState.psi must be a one-dimensional vector")
        vector.setflags(write=False)
        object.__setattr__(self, "psi", vector)
        object.__setattr__(self, "time", float(self.time))
        object.__setattr__(self, "norm", float(self.norm))
        object.__setattr__(self, "energy", float(self.energy))
        object.__setattr__(self, "energy_variance", float(self.energy_variance))
        object.__setattr__(self, "is_stable", bool(self.is_stable))
        if not isinstance(self.metadata, dict):
            raise TypeError("QuantumState.metadata must be a dict")
        object.__setattr__(self, "metadata", deepcopy(self.metadata))


class QuantumSolver(ABC):
    """Public interface consumed by the QALC orchestration layer."""

    @abstractmethod
    def step(self, dt: float) -> None:
        """Advance the solver by the requested time interval."""
        raise NotImplementedError

    @abstractmethod
    def get_state(self) -> QuantumState:
        """Return a detached snapshot of the current quantum state."""
        raise NotImplementedError

    @abstractmethod
    def get_symbolic_laws(self) -> dict[str, sp.Expr]:
        """Return symbolic residual expressions audited by the verifier."""
        raise NotImplementedError

    @abstractmethod
    def stability_dt(self) -> float:
        """Return the solver's characteristic time scale from its H norm."""
        raise NotImplementedError

    @abstractmethod
    def occupied_projector(self, E_F: float) -> np.ndarray:
        """Return the projector onto states below the supplied Fermi energy."""
        raise NotImplementedError

    @abstractmethod
    def topology(self) -> dict[str, Any]:
        """Return available topological diagnostics and their validity status."""
        raise NotImplementedError

    def analytic_reference(self) -> Callable[[float], np.ndarray] | None:
        """Return an exact wavefunction reference when the solver has one."""
        return None


@dataclass(frozen=True)
class SentinelConfig:
    """Numerical guard thresholds; defaults are the Stage 1 specification."""

    norm_tolerance: float = 1.0e-10
    relative_energy_tolerance: float = 1.0e-8

    def __post_init__(self) -> None:
        # Sentinel thresholds are meaningful only when finite and non-negative.
        if not math.isfinite(self.norm_tolerance) or self.norm_tolerance < 0.0:
            raise ValueError("norm_tolerance must be finite and non-negative")
        # Energy drift thresholds follow the same finite, non-negative requirement.
        if (
            not math.isfinite(self.relative_energy_tolerance)
            or self.relative_energy_tolerance < 0.0
        ):
            raise ValueError("relative_energy_tolerance must be finite and non-negative")


@dataclass(frozen=True)
class SentinelViolation:
    code: str
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)


class Sentinel:
    """Fail-fast checks applied before a state is passed to the verifier."""

    def __init__(self, config: SentinelConfig | None = None) -> None:
        self.config = config or SentinelConfig()

    @staticmethod
    def _metadata_has_non_finite(value: Any) -> bool:
        """Recursively detect non-finite numeric values in state metadata."""
        if isinstance(value, dict):
            return any(Sentinel._metadata_has_non_finite(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return any(Sentinel._metadata_has_non_finite(item) for item in value)
        if isinstance(value, np.ndarray):
            return not bool(np.all(np.isfinite(value)))
        if isinstance(value, (complex, np.complexfloating)):
            return not bool(np.isfinite(value.real) and np.isfinite(value.imag))
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
            value, (bool, np.bool_)
        ):
            return not bool(np.isfinite(value))
        return False

    def inspect(
        self,
        state: QuantumState,
        *,
        initial_energy: float | None = None,
        time_independent_hamiltonian: bool = True,
    ) -> SentinelViolation | None:
        """Return the first violated law, or ``None`` when the state is safe."""
        scalar_fields = {
            "time": state.time,
            "norm": state.norm,
            "energy": state.energy,
            "energy_variance": state.energy_variance,
        }
        if initial_energy is not None:
            scalar_fields["initial_energy"] = initial_energy
        for field_name, value in scalar_fields.items():
            if not bool(np.isfinite(value)):
                return SentinelViolation(
                    code="non_finite_state",
                    reason=f"non_finite_state: field '{field_name}' is not finite",
                    metrics={"field": field_name},
                )

        # A non-finite wavefunction has no valid probability or expectation values.
        if not bool(np.all(np.isfinite(state.psi))):
            return SentinelViolation(
                code="non_finite_state",
                reason="non_finite_state: wavefunction contains a non-finite value",
                metrics={"field": "psi"},
            )

        if self._metadata_has_non_finite(state.metadata):
            return SentinelViolation(
                code="non_finite_state",
                reason="non_finite_state: metadata contains a non-finite value",
                metrics={"field": "metadata"},
            )

        # The probability norm is the wavefunction inner product <psi|psi>.
        measured_norm = float(np.real(np.vdot(state.psi, state.psi)))
        if not math.isfinite(measured_norm):
            return SentinelViolation(
                code="non_finite_state",
                reason="non_finite_state: recomputed wavefunction norm is not finite",
                metrics={"field": "recomputed_norm"},
            )

        # Probability conservation requires the measured inner product to remain one.
        norm_error = abs(measured_norm - 1.0)
        if norm_error > self.config.norm_tolerance:
            return SentinelViolation(
                code="norm_conservation",
                reason=(
                    "norm_conservation violated: "
                    f"|<psi|psi> - 1| = {norm_error:.17g} exceeds "
                    f"{self.config.norm_tolerance:.17g}"
                ),
                metrics={"measured_norm": measured_norm, "norm_error": norm_error},
            )

        # The reported norm must describe the same wavefunction snapshot.
        reported_norm_error = abs(state.norm - measured_norm)
        if reported_norm_error > self.config.norm_tolerance:
            return SentinelViolation(
                code="norm_consistency",
                reason=(
                    "norm_consistency violated: reported norm differs from "
                    "the wavefunction inner product"
                ),
                metrics={
                    "reported_norm": state.norm,
                    "measured_norm": measured_norm,
                    "difference": reported_norm_error,
                },
            )

        if not state.is_stable:
            return SentinelViolation(
                code="solver_instability",
                reason="solver_instability: solver marked the state as unstable",
            )

        # A relative energy drift is meaningful here only for a time-independent H.
        if time_independent_hamiltonian and initial_energy is not None:
            # Measure the change in expected energy from the validated initial state.
            energy_difference = abs(state.energy - initial_energy)
            # The initial energy magnitude is the scale used for relative drift.
            energy_scale = abs(initial_energy)
            if energy_scale == 0.0:
                # With a zero reference energy, any nonzero drift has unbounded relative error.
                relative_energy_drift = 0.0 if energy_difference == 0.0 else math.inf
            else:
                # Relative drift compares the change in energy with its initial magnitude.
                relative_energy_drift = energy_difference / energy_scale
            if not math.isfinite(relative_energy_drift):
                return SentinelViolation(
                    code="energy_conservation",
                    reason="energy_conservation violated: relative energy drift is undefined",
                    metrics={"energy_difference": energy_difference},
                )
            # Halt when conserved energy changes beyond the configured relative-drift limit.
            if relative_energy_drift > self.config.relative_energy_tolerance:
                return SentinelViolation(
                    code="energy_conservation",
                    reason=(
                        "energy_conservation violated: relative drift "
                        f"{relative_energy_drift:.17g} exceeds "
                        f"{self.config.relative_energy_tolerance:.17g}"
                    ),
                    metrics={"relative_energy_drift": relative_energy_drift},
                )

        localizer_gap_status = state.metadata.get("localizer_gapped")
        if localizer_gap_status is not None and not bool(localizer_gap_status):
            return SentinelViolation(
                code="localizer_ungapped",
                reason="localizer_ungapped: run halted because the localizer is not gapped",
            )

        return None

    @staticmethod
    def localizer_result(value: Any, *, is_gapped: bool | None) -> float | str:
        """Never expose a numerical localizer index when its gap is not established."""
        if is_gapped is not True:
            return "UNDEFINED"
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError("a gapped localizer result must be finite")
        return numeric_value


@dataclass
class ExperimentReport:
    """Serializable outcome of an orchestrated experiment."""

    completed: bool
    reason: str | None
    steps_completed: int
    final_state: QuantumState | None
    max_residuals: dict[str, float] = field(default_factory=dict)
    residual_history: list[dict[str, Any]] = field(default_factory=list)
    halt_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation; invalid state data is never emitted."""
        state_payload = _state_to_json_dict(self.final_state)
        return {
            "completed": bool(self.completed),
            "reason": self.reason,
            "halt_code": self.halt_code,
            "steps_completed": int(self.steps_completed),
            "final_state": state_payload,
            "max_residuals": _json_safe(self.max_residuals),
            "residual_history": _json_safe(self.residual_history),
        }

    def to_json(self) -> str:
        """Serialize with strict JSON rules that reject NaN and infinity tokens."""
        return json.dumps(self.to_dict(), allow_nan=False, sort_keys=True)


class Orchestrator:
    """Run a solver while checking sentinels before every symbolic audit."""

    def __init__(
        self,
        solver: QuantumSolver,
        *,
        sentinel: Sentinel | None = None,
        time_independent_hamiltonian: bool = True,
    ) -> None:
        self._solver = solver
        self._sentinel = sentinel or Sentinel()
        self._time_independent_hamiltonian = bool(time_independent_hamiltonian)

    @staticmethod
    def _symbol_values(
        state: QuantumState, initial_energy: float
    ) -> dict[str, float]:
        """Expose state observables, not solver internals, to SymPy laws."""
        return {
            "norm": state.norm,
            "energy": state.energy,
            "energy_0": initial_energy,
            "time": state.time,
            "time_0": 0.0,
        }

    def run(self, *, dt: float, steps: int) -> ExperimentReport:
        """Execute a deterministic sequence and stop at the first failed guard."""
        # A propagation run cannot contain a negative number of time steps.
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("steps must be a non-negative integer")
        # The requested time interval must be finite before any state is advanced.
        if not math.isfinite(float(dt)):
            raise ValueError("dt must be finite")

        try:
            initial_state = self._solver.get_state()
        except Exception as exc:
            return ExperimentReport(
                completed=False,
                reason=f"solver_state_error: {exc}",
                halt_code="solver_state_error",
                steps_completed=0,
                final_state=None,
            )
        if not isinstance(initial_state, QuantumState):
            return ExperimentReport(
                completed=False,
                reason="solver_state_error: get_state() did not return QuantumState",
                halt_code="solver_state_error",
                steps_completed=0,
                final_state=None,
            )
        initial_violation = self._sentinel.inspect(
            initial_state,
            time_independent_hamiltonian=self._time_independent_hamiltonian,
        )
        if initial_violation is not None:
            return ExperimentReport(
                completed=False,
                reason=initial_violation.reason,
                halt_code=initial_violation.code,
                steps_completed=0,
                final_state=initial_state,
            )

        # The initial energy becomes the reference only after its state passed the sentinel.
        initial_energy = initial_state.energy
        try:
            verifier = SymbolicVerifier(self._solver.get_symbolic_laws())
            initial_residuals = verifier.evaluate(
                self._symbol_values(initial_state, initial_energy)
            )
        except (VerificationError, TypeError, ValueError, KeyError) as exc:
            return ExperimentReport(
                completed=False,
                reason=f"symbolic_verification_error: {exc}",
                halt_code="symbolic_verification_error",
                steps_completed=0,
                final_state=initial_state,
            )

        residual_history: list[dict[str, Any]] = [
            {"step": 0, "time": initial_state.time, "residuals": initial_residuals}
        ]

        last_verified_state = initial_state
        for step_index in range(1, steps + 1):
            try:
                self._solver.step(float(dt))
                current_state = self._solver.get_state()
            except Exception as exc:
                return ExperimentReport(
                    completed=False,
                    reason=f"solver_step_error: {exc}",
                    halt_code="solver_step_error",
                    # Count only steps whose resulting states passed the sentinels.
                    steps_completed=step_index - 1,
                    final_state=last_verified_state,
                    max_residuals=verifier.max_residuals,
                    residual_history=residual_history,
                )
            if not isinstance(current_state, QuantumState):
                return ExperimentReport(
                    completed=False,
                    reason="solver_state_error: get_state() did not return QuantumState",
                    halt_code="solver_state_error",
                    # Count only steps whose resulting states passed the sentinels.
                    steps_completed=step_index - 1,
                    final_state=last_verified_state,
                    max_residuals=verifier.max_residuals,
                    residual_history=residual_history,
                )

            # Sentinels run before the state is supplied to the symbolic verifier.
            violation = self._sentinel.inspect(
                current_state,
                initial_energy=initial_energy,
                time_independent_hamiltonian=self._time_independent_hamiltonian,
            )
            if violation is not None:
                return ExperimentReport(
                    completed=False,
                    reason=violation.reason,
                    halt_code=violation.code,
                    steps_completed=step_index,
                    final_state=current_state,
                    max_residuals=verifier.max_residuals,
                    residual_history=residual_history,
                )

            try:
                residuals = verifier.evaluate(
                    self._symbol_values(current_state, initial_energy)
                )
            except (VerificationError, TypeError, ValueError, KeyError) as exc:
                return ExperimentReport(
                    completed=False,
                    reason=f"symbolic_verification_error: {exc}",
                    halt_code="symbolic_verification_error",
                    steps_completed=step_index,
                    final_state=current_state,
                    max_residuals=verifier.max_residuals,
                    residual_history=residual_history,
                )

            residual_history.append(
                {"step": step_index, "time": current_state.time, "residuals": residuals}
            )
            last_verified_state = current_state

        return ExperimentReport(
            completed=True,
            reason=None,
            halt_code=None,
            steps_completed=steps,
            final_state=last_verified_state,
            max_residuals=verifier.max_residuals,
            residual_history=residual_history,
        )


class DummyDiagonalSolver(QuantumSolver):
    r"""Exact reference solver for a finite diagonal Hamiltonian.

    In plain English, each basis state is uncoupled from the others and has
    its own real energy; each amplitude evolves with its exact phase. This solver
    is a verification fixture, not a spatial or topological physical model.
    """

    def __init__(self, energies: np.ndarray, psi0: np.ndarray) -> None:
        # The diagonal entries are real energy eigenvalues in eV.
        energy_values = np.asarray(energies, dtype=np.float64).copy()
        initial_vector = np.asarray(psi0, dtype=np.complex128).copy()
        if energy_values.ndim != 1 or initial_vector.ndim != 1:
            raise ValueError("energies and psi0 must be one-dimensional")
        if energy_values.size == 0 or energy_values.size != initial_vector.size:
            raise ValueError("energies and psi0 must have the same nonzero length")
        if not bool(np.all(np.isfinite(energy_values))):
            raise ValueError("energies must be finite")
        if not bool(np.all(np.isfinite(initial_vector))):
            raise ValueError("psi0 must be finite")

        self._energies = energy_values
        self._energies.setflags(write=False)
        # The fixture Hamiltonian is explicitly diagonal in the supplied basis.
        self._hamiltonian = np.diag(energy_values.astype(np.complex128))
        self._hamiltonian.setflags(write=False)
        self._psi0 = initial_vector
        self._psi0.setflags(write=False)
        self._time = 0.0
        self._state = self._make_state(initial_vector, self._time)

    @property
    def hamiltonian(self) -> np.ndarray:
        """Read-only diagonal Hamiltonian used by this reference solver."""
        return self._hamiltonian

    def _make_state(self, vector: np.ndarray, time: float) -> QuantumState:
        # The squared wavefunction norm is the probability inner product <psi|psi>.
        norm_value = float(np.real(np.vdot(vector, vector)))
        # A diagonal Hamiltonian acts on each amplitude by its corresponding eigenvalue.
        h_psi = self._energies * vector
        # The energy expectation is the real part of <psi|H|psi>.
        energy_value = float(np.real(np.vdot(vector, h_psi)))
        # The second energy moment is <psi|H^2|psi> for this diagonal Hamiltonian.
        energy_second_moment = float(
            np.real(np.vdot(vector, self._energies * h_psi))
        )
        # Energy variance subtracts the square of the mean from the second moment.
        variance_value = energy_second_moment - energy_value * energy_value
        return QuantumState(
            time=time,
            psi=vector,
            norm=norm_value,
            energy=energy_value,
            energy_variance=variance_value,
            is_stable=True,
            metadata={"solver": "DummyDiagonalSolver", "hamiltonian": "diagonal"},
        )

    def step(self, dt: float) -> None:
        """Advance by evaluating the closed-form state at the new time."""
        interval = float(dt)
        if not math.isfinite(interval):
            raise ValueError("dt must be finite")
        # Time-independent diagonal energy eigenstates acquire only their exact phases.
        self._time = self._time + interval
        # With hbar = 1, each amplitude phase is exp(-i * energy * time).
        phase = np.exp(-1j * self._energies * self._time)
        self._state = self._make_state(self._psi0 * phase, self._time)

    def get_state(self) -> QuantumState:
        """Return a fresh immutable snapshot."""
        return QuantumState(
            time=self._state.time,
            psi=self._state.psi,
            norm=self._state.norm,
            energy=self._state.energy,
            energy_variance=self._state.energy_variance,
            is_stable=self._state.is_stable,
            metadata=self._state.metadata,
        )

    def get_symbolic_laws(self) -> dict[str, sp.Expr]:
        """Return SymPy residuals for probability and energy conservation."""
        norm_symbol = sp.Symbol("norm", real=True)
        energy_symbol = sp.Symbol("energy", real=True)
        initial_energy_symbol = sp.Symbol("energy_0", real=True)
        # Probability conservation says the squared norm remains equal to one.
        norm_law = norm_symbol - sp.Integer(1)
        # A time-independent Hamiltonian conserves the energy expectation value.
        energy_law = energy_symbol - initial_energy_symbol
        return {
            "norm_conservation": norm_law,
            "energy_conservation": energy_law,
        }

    def stability_dt(self) -> float:
        """Return the inverse spectral scale, not a claimed stability limit."""
        # For a diagonal Hermitian matrix, its spectral norm is the largest |energy|.
        spectral_norm = float(np.max(np.abs(self._energies)))
        if spectral_norm == 0.0:
            return math.inf
        # The inverse spectral norm is the characteristic time associated with H.
        return 1.0 / spectral_norm

    def occupied_projector(self, E_F: float) -> np.ndarray:
        """Project onto diagonal energy eigenstates strictly below E_F."""
        fermi_energy = float(E_F)
        if not math.isfinite(fermi_energy):
            raise ValueError("E_F must be finite")
        # Each occupied diagonal eigenstate contributes one unit projector.
        occupied = (self._energies < fermi_energy).astype(np.complex128)
        return np.diag(occupied)

    def topology(self) -> dict[str, Any]:
        """Explain why no spatial topological invariant is defined for this fixture."""
        return {
            "status": "UNDEFINED",
            "reason": (
                "The Stage 1 diagonal reference model has no spatial coordinates "
                "or position operators, so real-space topology is not defined."
            ),
        }

    def analytic_reference(self) -> Callable[[float], np.ndarray]:
        """Return the exact wavefunction at any requested time."""
        def reference(time: float) -> np.ndarray:
            requested_time = float(time)
            if not math.isfinite(requested_time):
                raise ValueError("reference time must be finite")
            # The closed-form solution multiplies each initial amplitude by its exact phase.
            phase = np.exp(-1j * self._energies * requested_time)
            return (self._psi0 * phase).copy()

        return reference


def _json_safe(value: Any) -> Any:
    """Convert common scientific Python values into strict-JSON-safe values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, (complex, np.complexfloating)):
        return {"real": _json_safe(float(np.real(value))), "imag": _json_safe(float(np.imag(value)))}
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def _state_to_json_dict(state: QuantumState | None) -> dict[str, Any] | None:
    """Serialize a state only when all of its physical numeric data is finite."""
    if state is None:
        return None
    scalar_values = (state.time, state.norm, state.energy, state.energy_variance)
    if not all(math.isfinite(float(value)) for value in scalar_values):
        return None
    if not bool(np.all(np.isfinite(state.psi))):
        return None
    # Complex amplitudes are represented as finite real/imaginary pairs in JSON.
    wavefunction = [
        {"real": float(amplitude.real), "imag": float(amplitude.imag)}
        for amplitude in state.psi
    ]
    return {
        "time": float(state.time),
        "psi": wavefunction,
        "norm": float(state.norm),
        "energy": float(state.energy),
        "energy_variance": float(state.energy_variance),
        "is_stable": bool(state.is_stable),
        "metadata": _json_safe(state.metadata),
    }
