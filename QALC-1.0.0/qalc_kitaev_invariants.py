"""Independent finite-size class-D invariants for the real Kitaev chain.

This module deliberately uses three distinct constructions:

1. The sign change of the real-space Majorana Pfaffian between periodic and
   antiperiodic boundary conditions (a ground-state fermion-parity switch).
2. The determinant sign of the zero-energy reflection matrix (implemented in
   :mod:`qalc_scattering`).
3. The largest Lyapunov exponent of the zero-energy Majorana recurrence.

The Pfaffian and recurrence methods here are restricted to real, nonzero
nearest-neighbour p-wave pairing. They are finite-size diagnostics; the
recurrence exponent is an asymptotic quantity estimated from a finite sample.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


class KitaevInvariantError(ValueError):
    """Raised when a requested Kitaev-chain invariant is ill-defined."""


def _finite_real(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise KitaevInvariantError(f"{name} must be finite and real")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise KitaevInvariantError(f"{name} must be finite and real") from exc
    if not math.isfinite(result):
        raise KitaevInvariantError(f"{name} must be finite and real")
    return result


def _profile(n_sites: int, disorder_amplitude: float, seed: int,
             disorder_profile) -> np.ndarray:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise KitaevInvariantError("seed must be an integer")
    if disorder_profile is None:
        rng = np.random.default_rng(int(seed))
        if disorder_amplitude == 0.0:
            return np.zeros(n_sites, dtype=np.float64)
        return rng.uniform(-disorder_amplitude, disorder_amplitude, size=n_sites)
    values = np.asarray(disorder_profile, dtype=np.float64)
    if values.shape != (n_sites,) or not np.all(np.isfinite(values)):
        raise KitaevInvariantError("disorder_profile must be finite with shape (n_sites,)")
    if np.max(np.abs(values), initial=0.0) > disorder_amplitude + 1.0e-12 * max(1.0, disorder_amplitude):
        raise KitaevInvariantError("disorder_profile exceeds disorder_amplitude")
    return values.copy()


def _real_pairing(pairing, tolerance: float) -> float:
    if isinstance(pairing, (bool, np.bool_)):
        raise KitaevInvariantError("pairing must be a finite nonzero real number")
    try:
        value = complex(pairing)
    except (TypeError, ValueError, OverflowError) as exc:
        raise KitaevInvariantError("pairing must be a finite nonzero real number") from exc
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise KitaevInvariantError("pairing must be finite")
    if abs(value.imag) > tolerance * max(1.0, abs(value.real)):
        raise KitaevInvariantError("this invariant implementation requires real pairing")
    if abs(value.real) <= tolerance:
        raise KitaevInvariantError("nonzero p-wave pairing is required")
    return float(value.real)


def _kitaev_ring_bdg(n_sites: int, hopping: float, chemical_potential: float,
                      pairing: float, profile: np.ndarray, twist: float) -> np.ndarray:
    """Build the real-space BdG ring with a U(1) boundary twist.

    The seam hopping and oriented p-wave pair bond both receive exp(i*twist).
    Only twist 0 (periodic) and pi (antiperiodic) are used by this module.
    """
    n = n_sites
    h = np.zeros((n, n), dtype=np.complex128)
    delta = np.zeros((n, n), dtype=np.complex128)
    np.fill_diagonal(h, -chemical_potential + profile)
    for j in range(n - 1):
        h[j, j + 1] = -hopping
        h[j + 1, j] = -hopping
        delta[j, j + 1] = pairing
        delta[j + 1, j] = -pairing
    phase = complex(np.exp(1j * twist))
    h[n - 1, 0] = -hopping * phase
    h[0, n - 1] = -hopping * phase.conjugate()
    delta[n - 1, 0] = pairing * phase
    delta[0, n - 1] = -pairing * phase.conjugate()
    return np.block([[h, delta], [-delta.conjugate(), -h.conjugate()]])


def _pfaffian_phase_logabs(matrix: np.ndarray, *, tolerance: float) -> tuple[int | None, float, float]:
    """Return real Pfaffian sign and log magnitude without multiplying pivots."""
    a0 = np.asarray(matrix, dtype=np.float64)
    if a0.ndim != 2 or a0.shape[0] != a0.shape[1] or a0.shape[0] % 2:
        raise KitaevInvariantError("Majorana matrix must be even-dimensional and square")
    if not np.all(np.isfinite(a0)):
        raise KitaevInvariantError("Majorana matrix contains NaN or infinity")
    scale = max(float(np.max(np.abs(a0), initial=0.0)), np.finfo(float).tiny)
    a = (a0 / scale).copy()
    skew_res = float(np.linalg.norm(a + a.T, ord="fro") / max(np.linalg.norm(a, ord="fro"), 1.0))
    if skew_res > 100.0 * tolerance:
        raise KitaevInvariantError(f"Majorana matrix is not skew-symmetric (residual {skew_res:.3e})")
    a = 0.5 * (a - a.T)
    n = a.shape[0]
    phase = 1.0
    logabs = 0.0
    cutoff = tolerance * max(1.0, float(np.linalg.norm(a, ord="fro")))
    for k in range(0, n - 1, 2):
        pivot_offset = k + 1 + int(np.argmax(np.abs(a[k, k + 1 :])))
        if abs(a[k, pivot_offset]) <= cutoff:
            return None, float("-inf"), skew_res
        if pivot_offset != k + 1:
            a[[k + 1, pivot_offset], :] = a[[pivot_offset, k + 1], :]
            a[:, [k + 1, pivot_offset]] = a[:, [pivot_offset, k + 1]]
            phase *= -1.0
        pivot = float(a[k, k + 1])
        phase *= 1.0 if pivot > 0.0 else -1.0
        logabs += math.log(abs(pivot)) + 0.5 * (n * math.log(scale) if k == 0 else 0.0)
        if k + 2 < n:
            b = a[k, k + 2 :].copy()
            c = a[k + 1, k + 2 :].copy()
            trailing = a[k + 2 :, k + 2 :]
            trailing += (np.outer(c, b) - np.outer(b, c)) / pivot
            a[k + 2 :, k + 2 :] = 0.5 * (trailing - trailing.T)
    return int(1 if phase > 0 else -1), float(logabs), skew_res


def kitaev_ring_pfaffian_parity_switch(
    n_sites: int,
    *,
    hopping: float = 1.0,
    chemical_potential: float = 0.0,
    pairing: complex = 0.5,
    disorder_amplitude: float = 0.0,
    disorder_seed: int = 20261130,
    disorder_profile=None,
    tolerance: float = 1.0e-11,
) -> dict:
    """Compute the PBC/APBC Majorana Pfaffian sign switch for a Kitaev ring.

    Returns ``-1`` for a parity switch (topological in the clean gapped
    model), ``+1`` for no switch, or ``None`` if either boundary condition
    is gapless/numerically singular. This is a finite-ring invariant.
    """
    if isinstance(n_sites, (bool, np.bool_)) or not isinstance(n_sites, (int, np.integer)) or int(n_sites) < 3:
        raise KitaevInvariantError("n_sites must be an integer >= 3")
    n = int(n_sites)
    t = _finite_real(hopping, "hopping")
    mu = _finite_real(chemical_potential, "chemical_potential")
    w = _finite_real(disorder_amplitude, "disorder_amplitude")
    tol = _finite_real(tolerance, "tolerance")
    if t == 0.0 or w < 0.0 or tol <= 0.0:
        raise KitaevInvariantError("hopping must be nonzero; disorder >= 0 and tolerance > 0")
    d = _real_pairing(pairing, tol)
    profile = _profile(n, w, disorder_seed, disorder_profile)
    eye = np.eye(n, dtype=np.complex128)
    majorana_u = np.block([[eye, eye], [-1j * eye, 1j * eye]]) / np.sqrt(2.0)
    records = []
    for boundary, twist in (("periodic", 0.0), ("antiperiodic", math.pi)):
        h_bdg = _kitaev_ring_bdg(n, t, mu, d, profile, twist)
        herm = float(np.linalg.norm(h_bdg - h_bdg.conj().T) / max(np.linalg.norm(h_bdg), 1.0))
        tau_x = np.block([[np.zeros((n, n)), eye], [eye, np.zeros((n, n))]])
        ph = float(np.linalg.norm(tau_x @ h_bdg.conj() @ tau_x + h_bdg) / max(np.linalg.norm(h_bdg), 1.0))
        h_majorana = majorana_u @ h_bdg @ majorana_u.conj().T
        majorana_imag = float(np.linalg.norm(h_majorana.real) / max(np.linalg.norm(h_majorana), 1.0))
        a_majorana = (-1j * h_majorana).real
        sign, logabs, skew = _pfaffian_phase_logabs(a_majorana, tolerance=tol)
        records.append({
            "boundary_condition": boundary,
            "pfaffian_sign": sign,
            "log_absolute_pfaffian": logabs,
            "hermiticity_residual": herm,
            "particle_hole_residual": ph,
            "majorana_reality_residual": majorana_imag,
            "majorana_skew_residual": skew,
        })
    signs = [record["pfaffian_sign"] for record in records]
    invariant = int(signs[0] * signs[1]) if all(sign in (-1, 1) for sign in signs) else None
    clean_gapless = False
    if w == 0.0 and np.max(np.abs(profile), initial=0.0) == 0.0:
        clean_gapless = abs(abs(mu) - 2.0 * abs(t)) <= tol
    return {
        "model": "real_spinless_kitaev_ring",
        "n_sites": n,
        "hopping": t,
        "chemical_potential": mu,
        "pairing": d,
        "disorder_amplitude": w,
        "disorder_seed": int(disorder_seed),
        "disorder_profile": profile.tolist(),
        "boundary_records": records,
        "periodic_antiperiodic_pfaffian_parity_switch": invariant,
        "classification": ("CLASS_D_PFAFFIAN_SWITCH" if invariant is not None else "UNDEFINED"),
        "clean_analytic_topological_criterion": (
            bool(abs(mu) < 2.0 * abs(t)) if w == 0.0 and not clean_gapless else None
        ),
        "clean_gapless_at_transition": bool(clean_gapless),
        "sign_convention": "-1 means opposite ground-state fermion-parity signs under PBC and APBC",
        "scope_warning": "Finite ring, real nearest-neighbour pairing. This parity switch is not a 2D Chern invariant or a proof of a disordered thermodynamic phase.",
    }


def kitaev_majorana_transfer_lyapunov(
    *,
    hopping: float = 1.0,
    chemical_potential: float = 0.0,
    pairing: complex = 0.5,
    disorder_amplitude: float = 0.0,
    seed: int = 20261130,
    iterations: int = 1000,
    disorder_profile=None,
    zero_tolerance: float = 1.0e-3,
) -> dict:
    """Estimate the *signed* zero-energy Majorana transfer exponents.

    For real pairing, one Majorana zero-mode sector obeys

        (|t|+|Delta|) psi[j+1] + (mu - V[j]) psi[j]
          + (|t|-|Delta|) psi[j-1] = 0.

    The associated 2x2 transfer product has two Lyapunov exponents. In the
    clean topological phase both are negative; in the clean trivial phase the
    largest is positive. A largest exponent near zero is reported as
    ``UNDEFINED``. This recurrence is independent of the BdG strip transfer
    matrix in :mod:`qalc_transfer_matrix`.

    The product is QR-stabilized along the supplied finite disorder profile.
    Use increasing profile lengths to assess convergence; do not interpret a
    single finite-length sign as a thermodynamic proof.
    """
    t = _finite_real(hopping, "hopping")
    mu = _finite_real(chemical_potential, "chemical_potential")
    w = _finite_real(disorder_amplitude, "disorder_amplitude")
    tol = _finite_real(zero_tolerance, "zero_tolerance")
    if t == 0.0 or w < 0.0 or tol <= 0.0:
        raise KitaevInvariantError("hopping must be nonzero; disorder >= 0 and zero_tolerance > 0")
    d_signed = _real_pairing(pairing, 1.0e-10)
    if isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, (int, np.integer)) or int(iterations) < 4:
        raise KitaevInvariantError("iterations must be an integer >= 4")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise KitaevInvariantError("seed must be an integer")
    n = int(iterations)
    profile = _profile(n, w, seed, disorder_profile)
    t_abs, d_abs = abs(t), abs(d_signed)
    denom = t_abs + d_abs
    if abs(t_abs - d_abs) <= 1.0e-12 * max(1.0, denom):
        raise KitaevInvariantError("this 2x2 recurrence is singular for |hopping| = |pairing|")
    transfer = np.eye(2, dtype=np.float64)
    accumulated = np.zeros(2, dtype=np.float64)
    for potential in profile:
        step = np.asarray([
            [-(mu - float(potential)) / denom, -(t_abs - d_abs) / denom],
            [1.0, 0.0],
        ], dtype=np.float64)
        q, r = np.linalg.qr(step @ transfer)
        diagonal = np.abs(np.diag(r))
        if np.any(diagonal <= np.finfo(float).tiny):
            raise KitaevInvariantError("Majorana transfer product became numerically singular")
        accumulated += np.log(diagonal)
        transfer = q
    exponents = np.sort(accumulated / float(n))[::-1]
    largest, smallest = float(exponents[0]), float(exponents[1])
    exponent_sum_expected = math.log(abs((t_abs - d_abs) / (t_abs + d_abs)))
    sum_residual = abs(float(np.sum(exponents)) - exponent_sum_expected)
    if largest < -tol:
        index, classification = -1, "TOPOLOGICAL_CANDIDATE"
    elif largest > tol:
        index, classification = 1, "TRIVIAL_CANDIDATE"
    else:
        index, classification = None, "UNDEFINED_NEAR_ZERO_EXPONENT"
    return {
        "model": "real_spinless_kitaev_majorana_recurrence",
        "iterations": n,
        "hopping": t,
        "chemical_potential": mu,
        "pairing": d_signed,
        "disorder_amplitude": w,
        "seed": int(seed),
        "disorder_profile": profile.tolist(),
        "lyapunov_exponents_descending": [largest, smallest],
        "largest_lyapunov_exponent": largest,
        "smallest_lyapunov_exponent": smallest,
        "exponent_sum_expected": exponent_sum_expected,
        "exponent_sum_residual": float(sum_residual),
        "majorana_transfer_index": index,
        "classification": classification,
        "sign_convention": "largest exponent < 0: topological candidate; > 0: trivial candidate",
        "scope_warning": "Finite-length zero-energy Majorana recurrence. Verify convergence with length and compare with independent invariants; a finite sample is not a thermodynamic phase proof.",
    }



def kitaev_majorana_transfer_lyapunov_grid(
    chemical_potentials,
    *,
    hopping: float = 1.0,
    pairing: complex = 0.5,
    disorder_amplitude: float = 0.0,
    seed: int = 20261130,
    iterations: int = 1000,
    disorder_profile=None,
    zero_tolerance: float = 1.0e-3,
) -> dict:
    """Vectorized signed Majorana Lyapunov exponents for many chemical potentials.

    This uses the same recurrence and QR convention as
    :func:`kitaev_majorana_transfer_lyapunov`, but batches the independent 2x2
    QR factorizations over the chemical-potential grid. It is intended for
    parameter sweeps; regression tests compare it against the scalar solver.
    """
    t = _finite_real(hopping, "hopping")
    w = _finite_real(disorder_amplitude, "disorder_amplitude")
    tol = _finite_real(zero_tolerance, "zero_tolerance")
    if t == 0.0 or w < 0.0 or tol <= 0.0:
        raise KitaevInvariantError("hopping must be nonzero; disorder >= 0 and zero_tolerance > 0")
    raw_mu_values = tuple(chemical_potentials)
    if any(isinstance(value, (bool, np.bool_)) for value in raw_mu_values):
        raise KitaevInvariantError("chemical_potentials must be real numbers, not booleans")
    mu_values = np.asarray(raw_mu_values, dtype=np.float64)
    if mu_values.ndim != 1 or mu_values.size == 0 or not np.all(np.isfinite(mu_values)):
        raise KitaevInvariantError("chemical_potentials must be a non-empty finite 1D sequence")
    if isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, (int, np.integer)) or int(iterations) < 4:
        raise KitaevInvariantError("iterations must be an integer >= 4")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise KitaevInvariantError("seed must be an integer")
    d_signed = _real_pairing(pairing, 1.0e-10)
    n = int(iterations)
    profile = _profile(n, w, seed, disorder_profile)
    t_abs, d_abs = abs(t), abs(d_signed)
    denom = t_abs + d_abs
    if abs(t_abs - d_abs) <= 1.0e-12 * max(1.0, denom):
        raise KitaevInvariantError("this 2x2 recurrence is singular for |hopping| = |pairing|")

    count = int(mu_values.size)
    transfer = np.broadcast_to(np.eye(2, dtype=np.float64), (count, 2, 2)).copy()
    accumulated = np.zeros((count, 2), dtype=np.float64)
    offdiag = -(t_abs - d_abs) / denom
    for potential in profile:
        step = np.empty((count, 2, 2), dtype=np.float64)
        step[:, 0, 0] = -(mu_values - float(potential)) / denom
        step[:, 0, 1] = offdiag
        step[:, 1, 0] = 1.0
        step[:, 1, 1] = 0.0
        q, r = np.linalg.qr(step @ transfer)
        diagonal = np.abs(np.diagonal(r, axis1=1, axis2=2))
        if np.any(diagonal <= np.finfo(float).tiny):
            raise KitaevInvariantError("Majorana transfer product became numerically singular")
        accumulated += np.log(diagonal)
        transfer = q

    exponents = np.sort(accumulated / float(n), axis=1)[:, ::-1]
    largest = exponents[:, 0]
    smallest = exponents[:, 1]
    exponent_sum_expected = math.log(abs((t_abs - d_abs) / (t_abs + d_abs)))
    residuals = np.abs(np.sum(exponents, axis=1) - exponent_sum_expected)
    indices = [int(-1 if value < -tol else 1 if value > tol else 0) for value in largest]
    classifications = [
        "TOPOLOGICAL_CANDIDATE" if value == -1 else
        "TRIVIAL_CANDIDATE" if value == 1 else "UNDEFINED_NEAR_ZERO_EXPONENT"
        for value in indices
    ]
    return {
        "model": "real_spinless_kitaev_majorana_recurrence_grid",
        "iterations": n,
        "chemical_potentials": mu_values.tolist(),
        "hopping": t,
        "pairing": d_signed,
        "disorder_amplitude": w,
        "seed": int(seed),
        "disorder_profile": profile.tolist(),
        "largest_lyapunov_exponents": largest.tolist(),
        "smallest_lyapunov_exponents": smallest.tolist(),
        "exponent_sum_expected": exponent_sum_expected,
        "exponent_sum_residuals": residuals.tolist(),
        "majorana_transfer_indices": [None if value == 0 else value for value in indices],
        "classifications": classifications,
        "scope_warning": "Batched finite-length zero-energy recurrence; compare with longer lengths and independent invariants before interpreting a phase boundary.",
    }


def kitaev_majorana_riccati_lyapunov(
    *,
    hopping: float = 1.0,
    chemical_potential: float = 0.0,
    pairing: complex = 0.5,
    disorder_amplitude: float = 0.0,
    seed: int = 20261130,
    iterations: int = 1000,
    disorder_profile=None,
    zero_tolerance: float = 1.0e-3,
    pole_tolerance: float = 1.0e-12,
) -> dict:
    """Estimate the largest zero-energy Majorana exponent by a Riccati map.

    Starting from the scalar recurrence

        (|t|+|Δ|) ψ[j+1] + (μ-V[j]) ψ[j]
          + (|t|-|Δ|) ψ[j-1] = 0,

    the projective ratio ``r[j] = ψ[j] / ψ[j-1]`` obeys the Möbius/Riccati
    update

        r[j+1] = -(μ-V[j])/(|t|+|Δ|)
                 - ((|t|-|Δ|)/(|t|+|Δ|)) / r[j].

    This implementation evolves the homogeneous pair ``(ψ[j], ψ[j-1])`` and
    renormalizes it after every step. That is the pole-safe projective form of
    the Riccati map: zeros of ``ψ[j-1]`` are ordinary chart changes rather than
    numerical infinities. The accumulated logarithmic normalization estimates
    the growth rate of a generic solution, i.e. the largest Lyapunov exponent.

    Unlike the 2x2 QR solver, this propagates one projective solution and does
    not orthogonalize a full basis or estimate the second exponent. Finite-size
    convergence to the largest exponent must still be checked against length.
    """
    t = _finite_real(hopping, "hopping")
    mu = _finite_real(chemical_potential, "chemical_potential")
    w = _finite_real(disorder_amplitude, "disorder_amplitude")
    tol = _finite_real(zero_tolerance, "zero_tolerance")
    ptol = _finite_real(pole_tolerance, "pole_tolerance")
    if t == 0.0 or w < 0.0 or tol <= 0.0 or ptol <= 0.0:
        raise KitaevInvariantError("hopping must be nonzero; disorder >= 0 and tolerances > 0")
    d_signed = _real_pairing(pairing, 1.0e-10)
    if isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, (int, np.integer)) or int(iterations) < 4:
        raise KitaevInvariantError("iterations must be an integer >= 4")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise KitaevInvariantError("seed must be an integer")
    n = int(iterations)
    profile = _profile(n, w, seed, disorder_profile)
    t_abs, d_abs = abs(t), abs(d_signed)
    denom = t_abs + d_abs
    if abs(t_abs - d_abs) <= 1.0e-12 * max(1.0, denom):
        raise KitaevInvariantError("this 2x2 recurrence is singular for |hopping| = |pairing|")

    feedback = (t_abs - d_abs) / denom
    psi, psi_prev = 1.0, 0.0  # r[0] = infinity; the homogeneous chart is regular.
    accumulated_log_norm = 0.0
    projective_poles = 0
    for potential in profile:
        coefficient = -(mu - float(potential)) / denom
        next_psi = coefficient * psi - feedback * psi_prev
        next_prev = psi
        norm = math.hypot(next_psi, next_prev)
        if not math.isfinite(norm) or norm <= np.finfo(float).tiny:
            raise KitaevInvariantError("Riccati projective solution became numerically singular")
        accumulated_log_norm += math.log(norm)
        psi, psi_prev = next_psi / norm, next_prev / norm
        if abs(psi_prev) <= ptol:
            projective_poles += 1

    largest = float(accumulated_log_norm / n)
    ratio_defined = abs(psi_prev) > ptol
    final_ratio = float(psi / psi_prev) if ratio_defined else None
    if largest < -tol:
        index, classification = -1, "TOPOLOGICAL_CANDIDATE"
    elif largest > tol:
        index, classification = 1, "TRIVIAL_CANDIDATE"
    else:
        index, classification = None, "UNDEFINED_NEAR_ZERO_EXPONENT"
    return {
        "model": "real_spinless_kitaev_riccati_projective_recurrence",
        "iterations": n,
        "hopping": t,
        "chemical_potential": mu,
        "pairing": d_signed,
        "disorder_amplitude": w,
        "seed": int(seed),
        "disorder_profile": profile.tolist(),
        "largest_lyapunov_exponent": largest,
        "riccati_final_ratio": final_ratio,
        "riccati_final_ratio_defined": bool(ratio_defined),
        "projective_pole_count": int(projective_poles),
        "majorana_riccati_index": index,
        "classification": classification,
        "sign_convention": "largest Riccati growth exponent < 0: topological candidate; > 0: trivial candidate",
        "scope_warning": "Finite-length projective Riccati estimate of the largest zero-energy Majorana exponent. It does not estimate the second exponent; test length convergence and compare with independent invariants.",
    }
