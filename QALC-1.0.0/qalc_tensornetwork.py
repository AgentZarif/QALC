"""Optional Quimb MPS/DMRG bridge for a narrowly scoped spin-chain benchmark.

The QALC core remains independent of Quimb. This adapter delegates MPS and
two-site DMRG algorithms to Quimb and enables a reproducible comparison with
QALC's fixed-sector exact diagonalization.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
from numbers import Real
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from qalc_manybody import HeisenbergChainED, ManyBodyError


class QuimbBackendUnavailableError(ImportError):
    """Raised when the optional Quimb dependency is not installed."""


@dataclass(frozen=True, slots=True)
class QuimbDMRGResult:
    """Auditable output from an optional Quimb two-site DMRG calculation."""

    energy: float
    state_energy_expectation: float
    energy_variance: float
    converged: bool
    energy_history: tuple[float, ...]
    total_sz_expectation: float
    spin_dot_correlations: tuple[float, ...]
    entanglement_profile_bits: tuple[float, ...]
    bond_dimensions: tuple[int, ...]
    observed_bond_dimensions: tuple[int, ...]
    dmrg_solve_seconds: float
    cutoff: float
    tolerance: float
    max_sweeps: int
    quimb_version: str

    @property
    def sweep_count(self) -> int:
        """Number of recorded energy updates (Quimb energy-history entries)."""
        return len(self.energy_history)

    @property
    def max_observed_bond_dimension(self) -> int:
        """Largest internal bond dimension of the final MPS state."""
        return max(self.observed_bond_dimensions, default=1)


def _positive_real(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ManyBodyError(f"{label} must be a positive real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ManyBodyError(f"{label} must be finite and positive")
    return result


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ManyBodyError(f"{label} must be a positive integer")
    result = int(value)
    if result < 1:
        raise ManyBodyError(f"{label} must be a positive integer")
    return result


def _validate_model(model: HeisenbergChainED) -> None:
    if not isinstance(model, HeisenbergChainED):
        raise ManyBodyError("model must be a HeisenbergChainED instance")
    if model.n_sites < 2 or model.n_sites % 2:
        raise ManyBodyError("the initial Quimb bridge requires an even chain")
    if model.n_up != model.n_sites // 2:
        raise ManyBodyError(
            "the initial Quimb bridge requires the balanced total-Sz=0 sector"
        )
    if model.periodic:
        raise ManyBodyError("the initial Quimb bridge currently supports OBC only")
    if model.field_z != 0.0:
        raise ManyBodyError("the initial Quimb bridge requires zero longitudinal field")
    if model.exchange_xy <= 0.0 or not math.isclose(
        model.exchange_xy, model.exchange_z, rel_tol=0.0, abs_tol=1.0e-14
    ):
        raise ManyBodyError(
            "the initial Quimb bridge supports only the isotropic antiferromagnet "
            "with Jxy=Jz>0"
        )


def run_quimb_dmrg(
    model: HeisenbergChainED,
    *,
    bond_dimensions: Sequence[int] = (4, 8, 16, 32),
    cutoff: float = 1.0e-10,
    tolerance: float = 1.0e-10,
    max_sweeps: int = 8,
    verbosity: int = 0,
) -> QuimbDMRGResult:
    """Run Quimb DMRG2 for an even, OBC, zero-field isotropic AFM chain.

    The initial MPS is a Néel product state in the balanced total-Sz sector.
    The supported scope deliberately excludes periodic, anisotropic,
    finite-field, Hubbard, excited-state, and PEPS calculations.
    """
    _validate_model(model)

    if isinstance(bond_dimensions, (str, bytes)):
        raise ManyBodyError(
            "bond_dimensions must be a non-empty sequence of positive integers"
        )
    try:
        dims = tuple(
            _positive_integer(value, "bond dimension")
            for value in bond_dimensions
        )
    except TypeError as exc:
        raise ManyBodyError(
            "bond_dimensions must be a non-empty sequence of positive integers"
        ) from exc
    if not dims:
        raise ManyBodyError("bond_dimensions must not be empty")
    if any(right < left for left, right in zip(dims, dims[1:])):
        raise ManyBodyError("bond_dimensions must be non-decreasing")

    cutoff_value = _positive_real(cutoff, "cutoff")
    tolerance_value = _positive_real(tolerance, "tolerance")
    sweeps = _positive_integer(max_sweeps, "max_sweeps")
    if isinstance(verbosity, (bool, np.bool_)) or not isinstance(
        verbosity, (int, np.integer)
    ) or int(verbosity) not in (0, 1, 2):
        raise ManyBodyError("verbosity must be one of 0, 1, or 2")
    verbosity_value = int(verbosity)

    try:
        quimb = importlib.import_module("quimb")
        qtn = importlib.import_module("quimb.tensor")
    except ImportError as exc:
        raise QuimbBackendUnavailableError(
            "Quimb is optional. Install QALC with "
            "the tensornetwork extra on Python 3.11 or newer."
        ) from exc

    # Quimb's spin operators are S, not Pauli matrices. The identity
    # SxSx + SySy = (S+S- + S-S+)/2 fixes the factor of one half.
    builder = qtn.SpinHam1D(S=0.5, cyclic=False)
    builder += 0.5 * model.exchange_xy, "+", "-"
    builder += 0.5 * model.exchange_xy, "-", "+"
    builder += model.exchange_z, "Z", "Z"
    mpo = builder.build_mpo(model.n_sites)

    initial_state = qtn.MPS_neel_state(L=model.n_sites)
    dmrg = qtn.DMRG2(
        mpo,
        bond_dims=list(dims),
        cutoffs=cutoff_value,
        which="SA",
        p0=initial_state,
    )
    solve_started = perf_counter()
    converged = bool(
        dmrg.solve(
            tol=tolerance_value,
            max_sweeps=sweeps,
            verbosity=verbosity_value,
        )
    )
    dmrg_solve_seconds = perf_counter() - solve_started
    if not math.isfinite(dmrg_solve_seconds) or dmrg_solve_seconds < 0.0:
        raise ManyBodyError("Quimb returned an invalid DMRG solve duration")

    # Keep the configured schedule distinct from the actual final MPS bonds.
    # bond_sizes() reports the internal dimension of every OBC bond.
    try:
        observed_bond_dimensions = tuple(
            _positive_integer(value, "observed MPS bond dimension")
            for value in dmrg.state.bond_sizes()
        )
    except (AttributeError, TypeError) as exc:
        raise ManyBodyError(
            "Quimb did not expose the final MPS bond dimensions"
        ) from exc
    if len(observed_bond_dimensions) != model.n_sites - 1:
        raise ManyBodyError(
            "Quimb returned an unexpected number of MPS bond dimensions"
        )
    if any(value > max(dims) for value in observed_bond_dimensions):
        raise ManyBodyError(
            "the observed MPS bond dimension exceeds the configured maximum"
        )

    energy_value = complex(dmrg.energy)
    if not math.isfinite(energy_value.real) or not math.isfinite(
        energy_value.imag
    ):
        raise ManyBodyError("Quimb returned a non-finite DMRG energy")
    if abs(energy_value.imag) > 1.0e-10 * max(1.0, abs(energy_value.real)):
        raise ManyBodyError("Quimb returned a complex DMRG energy")
    energy = float(energy_value.real)

    history_values = []
    for raw_value in dmrg.energies:
        value = complex(raw_value)
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ManyBodyError("Quimb returned a non-finite DMRG energy history")
        if abs(value.imag) > 1.0e-10 * max(1.0, abs(value.real)):
            raise ManyBodyError("Quimb returned a complex DMRG energy history")
        history_values.append(float(value.real))
    history = tuple(history_values)

    # The Néel initial state and U(1)-conserving Hamiltonian keep the iteration
    # in the zero-magnetization Krylov sector in exact arithmetic. This measured
    # expectation is a numerical diagnostic, not a block-sparse symmetry proof.
    sz_operator = np.asarray(
        [[0.5, 0.0], [0.0, -0.5]], dtype=np.float64
    )
    total_sz = 0.0
    for site in range(model.n_sites):
        local_value = complex(
            dmrg.state.local_expectation(
                sz_operator, site, normalized=True
            )
        )
        if not math.isfinite(local_value.real) or not math.isfinite(
            local_value.imag
        ):
            raise ManyBodyError("Quimb returned a non-finite local magnetization")
        if abs(local_value.imag) > 1.0e-9:
            raise ManyBodyError("Quimb returned a complex local magnetization")
        total_sz += float(local_value.real)

    # Evaluate <H>, <H^2>, and ||psi||^2 by contracting the MPS with one
    # or two copies of the Hamiltonian MPO. This avoids materializing a dense
    # 2**N state vector or a dense many-body Hamiltonian.
    try:
        norm_value = complex(qtn.expec_TN_1D(dmrg.state.H, dmrg.state))
        first_moment_value = complex(
            qtn.expec_TN_1D(dmrg.state.H, mpo, dmrg.state)
        )
        second_moment_value = complex(
            qtn.expec_TN_1D(dmrg.state.H, mpo, mpo, dmrg.state)
        )
    except Exception as exc:
        raise ManyBodyError(
            "Quimb failed while contracting the MPS energy moments"
        ) from exc

    for label, value in (
        ("MPS norm", norm_value),
        ("MPS energy expectation", first_moment_value),
        ("MPS second energy moment", second_moment_value),
    ):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ManyBodyError(f"Quimb returned a non-finite {label}")
        if abs(value.imag) > 1.0e-9 * max(1.0, abs(value.real)):
            raise ManyBodyError(f"Quimb returned a complex {label}")
    norm_squared = float(norm_value.real)
    if norm_squared <= 0.0:
        raise ManyBodyError("Quimb returned a non-positive MPS norm")
    state_energy = float(first_moment_value.real / norm_squared)
    second_moment = float(second_moment_value.real / norm_squared)
    energy_variance = second_moment - state_energy**2
    variance_scale = max(1.0, abs(second_moment), state_energy**2)
    if energy_variance < -1.0e-10 * variance_scale:
        raise ManyBodyError(
            "Quimb returned a significantly negative energy variance"
        )
    energy_variance = max(0.0, float(energy_variance))
    if not math.isfinite(state_energy) or not math.isfinite(energy_variance):
        raise ManyBodyError("Quimb returned non-finite MPS energy diagnostics")

    # Evaluate local SU(2)-invariant bond observables from two-site
    # reduced density matrices, using spin-1/2 operators (not Pauli matrices).
    sx = 0.5 * np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    sy = 0.5 * np.asarray([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.asarray([[0.5, 0.0], [0.0, -0.5]], dtype=np.float64)
    spin_dot_operator = np.kron(sx, sx) + np.kron(sy, sy) + np.kron(sz, sz)
    spin_dot_values: list[float] = []
    for site in range(model.n_sites - 1):
        value = complex(
            dmrg.state.local_expectation(
                spin_dot_operator, (site, site + 1), normalized=True
            )
        )
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ManyBodyError("Quimb returned a non-finite spin correlation")
        if abs(value.imag) > 1.0e-9:
            raise ManyBodyError("Quimb returned a complex spin correlation")
        spin_dot_values.append(float(value.real))

    # Quimb's schmidt_values() returns the squared Schmidt singular values,
    # i.e. the reduced-density-matrix weights. Normalize them directly.
    entropy_values: list[float] = []
    for cut in range(1, model.n_sites):
        schmidt_weights = np.asarray(
            dmrg.state.schmidt_values(cut), dtype=np.float64
        )
        if schmidt_weights.ndim != 1 or schmidt_weights.size == 0:
            raise ManyBodyError("Quimb returned malformed Schmidt weights")
        if not np.all(np.isfinite(schmidt_weights)):
            raise ManyBodyError("Quimb returned non-finite Schmidt weights")
        probabilities = np.abs(schmidt_weights)
        probability_sum = float(np.sum(probabilities))
        if not math.isfinite(probability_sum) or probability_sum <= 0.0:
            raise ManyBodyError("Quimb returned a zero-norm Schmidt spectrum")
        probabilities /= probability_sum
        positive = probabilities[probabilities > 0.0]
        entropy = float(-np.sum(positive * np.log2(positive)))
        if not math.isfinite(entropy) or entropy < -1.0e-12:
            raise ManyBodyError("Quimb returned an invalid entanglement entropy")
        entropy_values.append(max(0.0, entropy))

    return QuimbDMRGResult(
        energy=energy,
        state_energy_expectation=state_energy,
        energy_variance=energy_variance,
        converged=converged,
        energy_history=history,
        total_sz_expectation=float(total_sz),
        spin_dot_correlations=tuple(spin_dot_values),
        entanglement_profile_bits=tuple(entropy_values),
        bond_dimensions=dims,
        observed_bond_dimensions=observed_bond_dimensions,
        dmrg_solve_seconds=float(dmrg_solve_seconds),
        cutoff=cutoff_value,
        tolerance=tolerance_value,
        max_sweeps=sweeps,
        quimb_version=str(getattr(quimb, "__version__", "unknown")),
    )


__all__ = [
    "QuimbBackendUnavailableError",
    "QuimbDMRGResult",
    "run_quimb_dmrg",
]
