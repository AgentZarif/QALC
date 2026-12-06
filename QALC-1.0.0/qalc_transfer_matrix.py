"""Quasi-1D transfer-matrix localization diagnostics for QALC's chiral p-wave BdG model.

The strip is finite/open in y and long/random in x.  In the column-local
Nambu ordering (particles y=0..M-1, then holes y=0..M-1), its block-tridiagonal
Hamiltonian has diagonal blocks A_x and upper off-diagonal block B:

    B psi[x+1] + A_x psi[x] + B^dagger psi[x-1] = E psi[x].

For invertible B the transfer matrix is

    (psi[x+1], psi[x])^T = T_x (psi[x], psi[x-1])^T,
    T_x = [[-B^-1(A_x-E I), -B^-1 B^dagger], [I, 0]].

QR stabilization estimates the Lyapunov exponents of products of T_x.
At E=0, Hermiticity implies the usual +/- exponent pairing (up to finite
sampling error).  The inverse of the smallest positive exponent is the
quasi-1D localization length of the strip at zero energy.

Scope: this is a quasi-1D transfer-matrix diagnostic for the specified
nearest-neighbour spinless chiral-p-wave BdG model.  It does not by itself
prove a two-dimensional mobility gap or determine a 2D thermodynamic phase.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


class TransferMatrixError(ValueError):
    """Raised when the strip transfer matrix is undefined or ill-conditioned."""


def _real(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TransferMatrixError(f"{name} must be finite and real")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TransferMatrixError(f"{name} must be finite and real") from exc
    if not math.isfinite(result):
        raise TransferMatrixError(f"{name} must be finite and real")
    return result


def _complex(value: complex, name: str) -> complex:
    if isinstance(value, (bool, np.bool_)):
        raise TransferMatrixError(f"{name} must be finite and complex")
    try:
        result = complex(value)
    except (TypeError, ValueError) as exc:
        raise TransferMatrixError(f"{name} must be finite and complex") from exc
    if not (math.isfinite(result.real) and math.isfinite(result.imag)):
        raise TransferMatrixError(f"{name} must be finite and complex")
    return result


def _positive_int(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise TransferMatrixError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class ChiralPWaveStripBlocks:
    """Block-tridiagonal representation of a finite open strip."""

    diagonal_blocks: tuple[np.ndarray, ...]
    forward_block: np.ndarray
    transverse_width: int
    length: int
    hopping: float
    chemical_potential: float
    pairing: complex


def chiral_pwave_strip_blocks(
    transverse_width: int,
    disorder_profile,
    *,
    hopping: float = 1.0,
    chemical_potential: float = -2.0,
    pairing: complex = 0.5,
) -> ChiralPWaveStripBlocks:
    """Build x-column blocks for a strip open in y.

    ``disorder_profile`` is a finite real array of shape ``(length, width)``;
    its first index is the longitudinal column and its second is the transverse
    site.  The pairing orientation is Delta_x=pairing and Delta_y=1j*pairing,
    matching ``chiral_pwave_square_lattice``.
    """
    width = _positive_int(transverse_width, "transverse_width", minimum=1)
    profile = np.asarray(disorder_profile, dtype=np.float64)
    if profile.ndim != 2 or profile.shape[1] != width or profile.shape[0] < 1:
        raise TransferMatrixError("disorder_profile must have shape (length, transverse_width)")
    if not np.all(np.isfinite(profile)):
        raise TransferMatrixError("disorder_profile must contain only finite values")
    t = _real(hopping, "hopping")
    mu = _real(chemical_potential, "chemical_potential")
    delta = _complex(pairing, "pairing")

    identity = np.eye(width, dtype=np.complex128)
    forward = np.block([
        [-t * identity, delta * identity],
        [-delta.conjugate() * identity, t * identity],
    ])
    diagonal_blocks = []
    for column_potential in profile:
        normal = np.diag(-mu + column_potential).astype(np.complex128)
        pair = np.zeros((width, width), dtype=np.complex128)
        for y in range(width - 1):
            normal[y, y + 1] = -t
            normal[y + 1, y] = -t
            pair[y, y + 1] = 1.0j * delta
            pair[y + 1, y] = -1.0j * delta
        diagonal = np.block([
            [normal, pair],
            [-pair.conjugate(), -normal.conjugate()],
        ])
        diagonal_blocks.append(diagonal)
    return ChiralPWaveStripBlocks(
        diagonal_blocks=tuple(diagonal_blocks),
        forward_block=forward,
        transverse_width=width,
        length=int(profile.shape[0]),
        hopping=t,
        chemical_potential=mu,
        pairing=delta,
    )


def clean_strip_bloch_gap(
    transverse_width: int,
    *,
    hopping: float = 1.0,
    chemical_potential: float = -2.0,
    pairing: complex = 0.5,
    mesh_size: int = 2001,
) -> dict:
    """Estimate the clean finite-width strip's minimum positive Bloch energy.

    The longitudinal momentum is sampled on a uniform mesh in [-pi, pi].
    This is a sampled band-gap diagnostic, not an exact minimization; `mesh_size`
    and the minimizing momentum are returned so grid sensitivity can be checked.
    """
    width = _positive_int(transverse_width, "transverse_width", minimum=1)
    count = _positive_int(mesh_size, "mesh_size", minimum=5)
    blocks = chiral_pwave_strip_blocks(
        width, np.zeros((1, width)), hopping=hopping,
        chemical_potential=chemical_potential, pairing=pairing,
    )
    diagonal = blocks.diagonal_blocks[0]
    forward = blocks.forward_block
    momenta = np.linspace(-np.pi, np.pi, count, dtype=np.float64)
    minimum_positive = float("inf")
    minimizing_momentum = None
    for momentum in momenta:
        bloch = diagonal + np.exp(1.0j * momentum) * forward + np.exp(-1.0j * momentum) * forward.conjugate().T
        energies = np.linalg.eigvalsh(bloch)
        positive = energies[energies > 1.0e-12]
        if positive.size and float(positive[0]) < minimum_positive:
            minimum_positive = float(positive[0])
            minimizing_momentum = float(momentum)
    if not math.isfinite(minimum_positive):
        raise TransferMatrixError("could not resolve a positive clean strip band")
    return {
        "transverse_width": width,
        "minimum_positive_energy_sampled": minimum_positive,
        "direct_gap_sampled": 2.0 * minimum_positive,
        "minimizing_momentum": minimizing_momentum,
        "mesh_size": count,
        "method": "uniform-grid minimum of the clean finite-width strip Bloch spectrum",
        "scope_warning": "sampled finite-width band gap; refine the momentum grid near small gaps",
    }


def _transfer_matrix(diagonal: np.ndarray, forward: np.ndarray, energy: float) -> np.ndarray:
    """Construct T by solving against B; avoid explicitly forming B inverse."""
    block_size = diagonal.shape[0]
    identity = np.eye(block_size, dtype=np.complex128)
    rhs = np.hstack((diagonal - energy * identity, forward.conjugate().T))
    try:
        solved = np.linalg.solve(forward, rhs)
    except np.linalg.LinAlgError as exc:
        raise TransferMatrixError("longitudinal BdG coupling block is singular") from exc
    top = -solved
    bottom = np.hstack((identity, np.zeros_like(identity)))
    return np.vstack((top, bottom))


def chiral_pwave_transfer_matrix_lyapunov(
    transverse_width: int,
    *,
    hopping: float = 1.0,
    chemical_potential: float = -2.0,
    pairing: complex = 0.5,
    energy: float = 0.0,
    disorder_amplitude: float = 0.0,
    seed: int = 20261129,
    iterations: int = 4000,
    burn_in: int = 400,
    zero_tolerance: float = 1.0e-9,
    disorder_profile=None,
) -> dict:
    """Estimate all Lyapunov exponents and the quasi-1D localization length.

    Disorder is independent onsite scalar disorder, uniform on [-W,+W], with
    one width-sized random vector drawn per longitudinal slice.  A QR step is
    applied after every slice.  `seed` reproduces the generated disorder
    sequence.  An explicit `disorder_profile` may be supplied with shape
    ``(burn_in + iterations, transverse_width)``; it contains physical onsite
    shifts, not unit-amplitude disorder values.

    The transfer formulation requires |hopping| != |pairing| because the
    longitudinal block has determinant proportional to |pairing|^2-hopping^2.
    This is a representation singularity, not a physical phase transition.
    """
    width = _positive_int(transverse_width, "transverse_width", minimum=1)
    steps = _positive_int(iterations, "iterations", minimum=2)
    warmup = _positive_int(burn_in, "burn_in", minimum=0)
    t = _real(hopping, "hopping")
    mu = _real(chemical_potential, "chemical_potential")
    delta = _complex(pairing, "pairing")
    e = _real(energy, "energy")
    disorder = _real(disorder_amplitude, "disorder_amplitude")
    ztol = _real(zero_tolerance, "zero_tolerance")
    if disorder < 0.0:
        raise TransferMatrixError("disorder_amplitude must be non-negative")
    if ztol <= 0.0:
        raise TransferMatrixError("zero_tolerance must be positive")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TransferMatrixError("seed must be an integer")
    singular_scale = max(t * t, abs(delta) ** 2, 1.0)
    if abs(t * t - abs(delta) ** 2) <= 1.0e-12 * singular_scale:
        raise TransferMatrixError(
            "transfer formulation is singular when |hopping| equals |pairing|; choose another representation or parameters"
        )

    block_size = 2 * width
    transfer_dimension = 2 * block_size
    identity_y = np.eye(width, dtype=np.complex128)
    forward = np.block([
        [-t * identity_y, delta * identity_y],
        [-delta.conjugate() * identity_y, t * identity_y],
    ])
    condition = float(np.linalg.cond(forward))
    if not math.isfinite(condition) or condition > 1.0e12:
        raise TransferMatrixError(f"longitudinal coupling block is too ill-conditioned ({condition:.3e})")

    rng = np.random.default_rng(int(seed))
    profile = None if disorder_profile is None else np.asarray(disorder_profile, dtype=np.float64)
    if profile is not None:
        expected_shape = (warmup + steps, width)
        if profile.shape != expected_shape or not np.all(np.isfinite(profile)):
            raise TransferMatrixError(f"disorder_profile must be finite with shape {expected_shape}")
        if float(np.max(np.abs(profile))) > disorder + 1.0e-12 * max(1.0, disorder):
            raise TransferMatrixError("explicit disorder_profile exceeds disorder_amplitude")
    q = np.eye(transfer_dimension, dtype=np.complex128)
    accumulated = np.zeros(transfer_dimension, dtype=np.float64)
    zero_energy_pairing_residual = 0.0
    for step in range(warmup + steps):
        if profile is not None:
            potential = profile[step]
        else:
            potential = rng.uniform(-disorder, disorder, size=width) if disorder > 0.0 else np.zeros(width)
        normal = np.diag(-mu + potential).astype(np.complex128)
        pair = np.zeros((width, width), dtype=np.complex128)
        for y in range(width - 1):
            normal[y, y + 1] = -t
            normal[y + 1, y] = -t
            pair[y, y + 1] = 1.0j * delta
            pair[y + 1, y] = -1.0j * delta
        diagonal = np.block([
            [normal, pair],
            [-pair.conjugate(), -normal.conjugate()],
        ])
        transfer = _transfer_matrix(diagonal, forward, e)
        q, r = np.linalg.qr(transfer @ q, mode="reduced")
        if step >= warmup:
            diagonal_r = np.abs(np.diag(r))
            if np.any(diagonal_r <= np.finfo(np.float64).tiny):
                raise TransferMatrixError("QR stabilization encountered a numerically singular factor")
            accumulated += np.log(diagonal_r)

    exponents_descending = accumulated / float(steps)
    exponents = np.sort(exponents_descending)
    positive = exponents[exponents > ztol]
    smallest_positive = float(np.min(positive)) if positive.size else None
    localization_length = (1.0 / smallest_positive) if smallest_positive is not None else None
    normalized_length = (localization_length / width) if localization_length is not None else None
    pairing_residual = None
    if abs(e) <= ztol:
        pairing_residual = float(np.max(np.abs(exponents + exponents[::-1])))

    return {
        "transverse_width": width,
        "transfer_dimension": transfer_dimension,
        "energy": e,
        "hopping": t,
        "chemical_potential": mu,
        "pairing": {"real": delta.real, "imag": delta.imag},
        "disorder_amplitude": disorder,
        "seed": int(seed),
        "iterations": steps,
        "burn_in": warmup,
        "lyapunov_exponents_ascending": [float(value) for value in exponents],
        "positive_exponent_count": int(positive.size),
        "expected_positive_exponent_count": int(block_size),
        "smallest_positive_lyapunov_exponent": smallest_positive,
        "quasi_1d_localization_length": localization_length,
        "normalized_localization_length_xi_over_width": normalized_length,
        "zero_energy_exponent_pairing_residual": pairing_residual,
        "longitudinal_block_condition_number": condition,
        "method": "slice-by-slice QR-stabilized product of class-D BdG transfer matrices",
        "boundary_geometry": "open transverse direction; infinitely long direction estimated by ergodic disorder sequence",
        "scope_warning": (
            "quasi-1D zero-energy localization diagnostic for finite strip width; "
            "not by itself a 2D thermodynamic mobility-gap or phase-transition proof"
        ),
    }


def quasi1d_localization_sweep(
    widths: Iterable[int] = (2, 3, 4),
    disorder_amplitudes: Iterable[float] = (0.0, 0.5, 1.0, 1.5, 2.0),
    seeds: Iterable[int] = (11, 29, 47),
    *,
    hopping: float = 1.0,
    chemical_potential: float = -2.0,
    pairing: complex = 0.5,
    energy: float = 0.0,
    iterations: int = 2500,
    burn_in: int = 300,
) -> dict:
    """Run matched-seed width/disorder sweeps and summarize Lyapunov data."""
    width_values = tuple(_positive_int(value, "width", minimum=1) for value in widths)
    disorder_values = tuple(_real(value, "disorder_amplitude") for value in disorder_amplitudes)
    seed_values = tuple(seeds)
    if not width_values or not disorder_values or not seed_values:
        raise TransferMatrixError("widths, disorder_amplitudes, and seeds must be non-empty")
    if len(set(width_values)) != len(width_values):
        raise TransferMatrixError("widths must be unique")
    if any(value < 0.0 for value in disorder_values):
        raise TransferMatrixError("disorder amplitudes must be non-negative")
    if len(set(disorder_values)) != len(disorder_values):
        raise TransferMatrixError("disorder amplitudes must be unique")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) for value in seed_values):
        raise TransferMatrixError("all seeds must be integers")
    if len(set(int(value) for value in seed_values)) != len(seed_values):
        raise TransferMatrixError("seeds must be unique")

    records = []
    n_slices = _positive_int(iterations, "iterations", minimum=2) + _positive_int(burn_in, "burn_in", minimum=0)
    max_width = max(width_values)
    for seed in seed_values:
        # One unit-amplitude disorder field per seed is shared across all widths
        # (by transverse prefixes) and all W values (by scalar rescaling).
        rng = np.random.default_rng(int(seed))
        base_profile = rng.uniform(-1.0, 1.0, size=(n_slices, max_width))
        for width in width_values:
            for disorder in disorder_values:
                profile = float(disorder) * base_profile[:, :width]
                result = chiral_pwave_transfer_matrix_lyapunov(
                    width, hopping=hopping, chemical_potential=chemical_potential,
                    pairing=pairing, energy=energy, disorder_amplitude=disorder,
                    seed=int(seed), iterations=iterations, burn_in=burn_in,
                    disorder_profile=profile,
                )
                records.append({
                    "transverse_width": width,
                    "disorder_amplitude": disorder,
                    "seed": int(seed),
                    "smallest_positive_lyapunov_exponent": result["smallest_positive_lyapunov_exponent"],
                    "quasi_1d_localization_length": result["quasi_1d_localization_length"],
                    "normalized_localization_length_xi_over_width": result["normalized_localization_length_xi_over_width"],
                    "zero_energy_exponent_pairing_residual": result["zero_energy_exponent_pairing_residual"],
                    "positive_exponent_count": result["positive_exponent_count"],
                })

    summaries = []
    for width in width_values:
        for disorder in disorder_values:
            group = [row for row in records if row["transverse_width"] == width and row["disorder_amplitude"] == disorder]
            gammas = np.asarray([
                row["smallest_positive_lyapunov_exponent"]
                for row in group if row["smallest_positive_lyapunov_exponent"] is not None
            ], dtype=np.float64)
            xis = np.asarray([
                row["normalized_localization_length_xi_over_width"]
                for row in group if row["normalized_localization_length_xi_over_width"] is not None
            ], dtype=np.float64)
            summaries.append({
                "transverse_width": width,
                "disorder_amplitude": disorder,
                "sample_count": len(group),
                "defined_lyapunov_count": int(gammas.size),
                "mean_smallest_positive_lyapunov_exponent": float(np.mean(gammas)) if gammas.size else None,
                "sd_smallest_positive_lyapunov_exponent": float(np.std(gammas, ddof=1)) if gammas.size > 1 else None,
                "se_smallest_positive_lyapunov_exponent": float(np.std(gammas, ddof=1) / np.sqrt(gammas.size)) if gammas.size > 1 else None,
                "mean_normalized_localization_length": float(np.mean(xis)) if xis.size else None,
                "sd_normalized_localization_length": float(np.std(xis, ddof=1)) if xis.size > 1 else None,
                "se_normalized_localization_length": float(np.std(xis, ddof=1) / np.sqrt(xis.size)) if xis.size > 1 else None,
                "scope": "finite-width quasi-1D ensemble summary; no 2D critical point inferred",
            })
    return {
        "records": records,
        "summaries": summaries,
        "model": "spinless square-lattice chiral p-wave BdG strip, open transverse boundary",
        "parameters": {
            "hopping": _real(hopping, "hopping"),
            "chemical_potential": _real(chemical_potential, "chemical_potential"),
            "pairing": {"real": _complex(pairing, "pairing").real, "imag": _complex(pairing, "pairing").imag},
            "energy": _real(energy, "energy"),
            "iterations": _positive_int(iterations, "iterations", minimum=2),
            "burn_in": _positive_int(burn_in, "burn_in", minimum=0),
            "seeds": [int(seed) for seed in seed_values],
        },
        "interpretation": (
            "Transfer-matrix Lyapunov exponents estimate quasi-1D localization lengths at the selected energy. "
            "Finite-width sweeps alone do not establish a 2D mobility gap, a thermodynamic critical point, or a universality class."
        ),
    }
