"""Class-D Pfaffian, boundary-twist, scaling, and localization diagnostics.

The methods here complement QALC's Chern/FHS and finite-torus Bott routines.
They are scoped to the spinless square-lattice chiral p-wave BdG benchmark
unless a function explicitly accepts a generic class-D matrix.

Important scope notes:
- The four-TRIM Pfaffian product is the strong Chern-parity indicator for
  this two-band lattice model, not a complete invariant for arbitrary BdG
  systems or weak/crystalline indices.
- Boundary twists act on the oriented seam hopping AND p-wave pair bond by
  exp(i theta), with the pairing field otherwise fixed. The resulting scan is
  a finite-system spectral-sensitivity diagnostic; it is not by itself a
  quantized response or a Majorana-protection proof.
- Inverse participation ratios are localization proxies for selected
  eigenstates. They do not establish a thermodynamic mobility gap.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Literal

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

from qalc_bdg import particle_hole_residual
from qalc_superconducting_topology import (
    SuperconductingTopologyError,
    chiral_pwave_bloch_hamiltonian,
    chiral_pwave_square_lattice,
)


class ClassDAnalysisError(ValueError):
    """Raised when a class-D diagnostic is not mathematically well-defined."""


def pfaffian(antisymmetric_matrix, *, tolerance: float = 1.0e-12) -> complex:
    """Compute the Pfaffian of a finite complex antisymmetric matrix.

    Uses pivoted O(n^3) skew-Gaussian elimination. The matrix must be square,
    even-dimensional, finite, and antisymmetric under transpose (not adjoint).
    """
    a = np.asarray(antisymmetric_matrix, dtype=np.complex128)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] % 2:
        raise ClassDAnalysisError("Pfaffian input must be an even-dimensional square matrix")
    if not np.all(np.isfinite(a)):
        raise ClassDAnalysisError("Pfaffian input contains NaN or infinity")
    tol = float(tolerance)
    if not math.isfinite(tol) or tol <= 0.0:
        raise ClassDAnalysisError("tolerance must be finite and positive")
    scale = max(float(np.linalg.norm(a, ord="fro")), 1.0)
    skew_error = float(np.linalg.norm(a + a.T, ord="fro")) / scale
    if skew_error > 100.0 * tol:
        raise ClassDAnalysisError(f"Pfaffian input is not antisymmetric (relative residual {skew_error:.3e})")
    a = 0.5 * (a - a.T)
    n = a.shape[0]
    result = 1.0 + 0.0j
    for k in range(0, n - 1, 2):
        pivot_offset = k + 1 + int(np.argmax(np.abs(a[k, k + 1 :])))
        if abs(a[k, pivot_offset]) <= tol * scale:
            return 0.0 + 0.0j
        if pivot_offset != k + 1:
            # Simultaneous row/column transposition is one odd permutation.
            a[[k + 1, pivot_offset], :] = a[[pivot_offset, k + 1], :]
            a[:, [k + 1, pivot_offset]] = a[:, [pivot_offset, k + 1]]
            result *= -1.0
        pivot = a[k, k + 1]
        result *= pivot
        if k + 2 < n:
            b = a[k, k + 2 :].copy()
            c = a[k + 1, k + 2 :].copy()
            trailing = a[k + 2 :, k + 2 :]
            trailing += (np.outer(c, b) - np.outer(b, c)) / pivot
            # Numerical cleanup preserves the exact skew structure.
            a[k + 2 :, k + 2 :] = 0.5 * (trailing - trailing.T)
    return complex(result)


def class_d_pfaffian_parity(
    *, hopping: float = 1.0, chemical_potential: float = -2.0,
    pairing: complex = 0.5, tolerance: float = 1.0e-10,
) -> dict:
    """Return the four-TRIM Pfaffian product for the square chiral p-wave model.

    At each particle-hole-invariant momentum K, A(K)=H(K) tau_x is
    antisymmetric in the particle-first convention. The product of the four
    Pfaffian signs gives (-1)^C for this gapped two-band class-D model.
    """
    t = float(hopping)
    mu = float(chemical_potential)
    delta = complex(pairing)
    tol = float(tolerance)
    if not all(math.isfinite(x) for x in (t, mu, delta.real, delta.imag, tol)) or tol <= 0:
        raise ClassDAnalysisError("model parameters and tolerance must be finite; tolerance must be positive")
    if abs(delta) == 0.0:
        raise ClassDAnalysisError("nonzero p-wave pairing is required")
    trim = ((0.0, 0.0), (math.pi, 0.0), (0.0, math.pi), (math.pi, math.pi))
    tau_x = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    values = []
    for kx, ky in trim:
        h = chiral_pwave_bloch_hamiltonian(
            kx, ky, hopping=t, chemical_potential=mu, pairing=delta
        )
        a = h @ tau_x
        skew_residual = float(np.linalg.norm(a + a.T, ord="fro") / max(np.linalg.norm(a), 1.0))
        if skew_residual > 1.0e-8:
            raise ClassDAnalysisError("H(K) tau_x is not antisymmetric at a particle-hole-invariant momentum")
        value = pfaffian(a, tolerance=tol)
        if abs(value) <= tol:
            raise ClassDAnalysisError("Pfaffian vanishes: a class-D gap closing is present at a TRIM")
        if abs(value.imag) > 1.0e-8 * max(1.0, abs(value.real)):
            raise ClassDAnalysisError("TRIM Pfaffian is not real within tolerance")
        sign = 1 if value.real > 0 else -1
        values.append({
            "momentum": [kx, ky],
            "pfaffian_real": float(value.real),
            "sign": sign,
            "antisymmetry_residual": skew_residual,
        })
    product_sign = int(np.prod([item["sign"] for item in values]))
    return {
        "class_d_pfaffian_parity": product_sign,
        "chern_parity": 0 if product_sign == 1 else 1,
        "trim_records": values,
        "formula": "product_K sign Pf[H(K) tau_x] = (-1)^C for this gapped two-band model",
        "scope": "strong Chern parity of the clean square-lattice spinless chiral p-wave model",
    }


def bdg_near_zero_localization(
    bdg_matrix, *, max_states: int = 12, dense_limit: int = 384,
    zero_window: float | None = None,
) -> dict:
    """Return near-zero BdG energies and physical-site inverse participation ratios.

    For each Nambu eigenvector, particle and hole weights are combined per
    physical site before calculating IPR=sum_i p_i^2. A uniform state has
    IPR approximately 1/N_sites; a site-localized state has a larger IPR.
    """
    matrix = sparse.csr_matrix(bdg_matrix, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] % 2:
        raise ClassDAnalysisError("BdG matrix must be square with an even dimension")
    dim = matrix.shape[0]
    if not np.all(np.isfinite(matrix.data)):
        raise ClassDAnalysisError("BdG matrix must contain only finite values")
    if particle_hole_residual(matrix) > 1.0e-9:
        raise ClassDAnalysisError("localization diagnostic requires particle-hole symmetry")
    if sparse.linalg.norm(matrix - matrix.getH()) > 1.0e-9 * max(sparse.linalg.norm(matrix), 1.0):
        raise ClassDAnalysisError("localization diagnostic requires a Hermitian matrix")
    if isinstance(max_states, bool) or int(max_states) < 2:
        raise ClassDAnalysisError("max_states must be an integer >= 2")
    if dim <= int(dense_limit):
        energies, vectors = eigh(matrix.toarray(), check_finite=True)
    else:
        k = min(int(max_states), dim - 2)
        energies, vectors = eigsh(matrix, k=k, sigma=0.0, which="LM")
        order = np.argsort(energies)
        energies, vectors = energies[order], vectors[:, order]
    n_sites = dim // 2
    selected = np.argsort(np.abs(energies))[: min(int(max_states), len(energies))]
    if zero_window is not None:
        window = float(zero_window)
        if not math.isfinite(window) or window < 0:
            raise ClassDAnalysisError("zero_window must be finite and non-negative")
        selected = np.asarray([i for i in selected if abs(float(energies[i])) <= window], dtype=int)
    records = []
    for index in selected:
        vector = vectors[:, int(index)]
        weights = np.abs(vector[:n_sites]) ** 2 + np.abs(vector[n_sites:]) ** 2
        weights /= max(float(np.sum(weights)), 1.0e-300)
        ipr = float(np.sum(weights**2))
        records.append({
            "energy": float(energies[int(index)]),
            "ipr": ipr,
            "participation_sites": float(1.0 / max(ipr, 1.0e-300)),
            "ipr_times_n_sites": float(ipr * n_sites),
        })
    return {
        "n_sites": int(n_sites),
        "bdg_dimension": int(dim),
        "states": records,
        "state_count": len(records),
        "mean_ipr": float(np.mean([r["ipr"] for r in records])) if records else None,
        "mean_participation_sites": float(np.mean([r["participation_sites"] for r in records])) if records else None,
        "mean_ipr_times_n_sites": float(np.mean([r["ipr_times_n_sites"] for r in records])) if records else None,
        "interpretation": "finite-size localization proxy only; not a proof of a mobility gap",
    }


def boundary_twist_spectral_flow(
    nx: int, ny: int, angles: Iterable[float], *, direction: Literal["x", "y"] = "x",
    hopping: float = 1.0, chemical_potential: float = -2.0,
    pairing: complex = 0.5, disorder_amplitude: float = 0.0,
    disorder_seed: int | None = None, levels_near_zero: int = 8,
    zero_tolerance: float = 1.0e-8,
) -> dict:
    """Scan the BdG spectrum as a 0..2pi boundary twist is inserted.

    The twist is applied to the oriented seam hopping and p-wave pairing bond
    together by :func:`chiral_pwave_square_lattice`. Each sampled matrix is
    checked for Hermiticity and particle-hole symmetry. The result is a
    spectral-flow/sensitivity record, not by itself a quantized invariant.
    """
    if direction not in {"x", "y"}:
        raise ClassDAnalysisError("direction must be 'x' or 'y'")
    values = np.asarray(list(angles), dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ClassDAnalysisError("angles must be a finite one-dimensional sequence with at least two values")
    if np.any(np.diff(values) <= 0):
        raise ClassDAnalysisError("angles must be strictly increasing")
    if isinstance(levels_near_zero, bool) or int(levels_near_zero) < 2:
        raise ClassDAnalysisError("levels_near_zero must be an integer >= 2")
    ztol = float(zero_tolerance)
    if not math.isfinite(ztol) or ztol < 0:
        raise ClassDAnalysisError("zero_tolerance must be finite and non-negative")
    records = []
    matrices = []
    for theta in values:
        kwargs = {"twist_x": float(theta), "twist_y": 0.0} if direction == "x" else {"twist_x": 0.0, "twist_y": float(theta)}
        model = chiral_pwave_square_lattice(
            nx, ny, hopping=hopping, chemical_potential=chemical_potential,
            pairing=pairing, boundary="periodic", disorder_amplitude=disorder_amplitude,
            disorder_seed=disorder_seed, **kwargs,
        )
        matrix = model.hamiltonian
        ph_res = float(particle_hole_residual(matrix))
        herm_res = float(sparse.linalg.norm(matrix - matrix.getH()) / max(sparse.linalg.norm(matrix), 1.0))
        if ph_res > 1.0e-9 or herm_res > 1.0e-10:
            raise ClassDAnalysisError("twisted BdG matrix failed Hermiticity or particle-hole validation")
        eig = np.linalg.eigvalsh(matrix.toarray())
        positive = eig[eig > ztol]
        min_positive = float(np.min(positive)) if positive.size else 0.0
        nearest = np.argsort(np.abs(eig))[: int(levels_near_zero)]
        records.append({
            "twist_angle": float(theta),
            "minimum_positive_energy": min_positive,
            "occupied_unoccupied_gap": float(2.0 * min_positive),
            "near_zero_count": int(np.count_nonzero(np.abs(eig) <= ztol)),
            "levels_nearest_zero": [float(eig[i]) for i in nearest],
            "particle_hole_residual": ph_res,
            "hermiticity_residual": herm_res,
        })
        matrices.append(matrix)
    endpoint_residual = None
    if abs(values[0]) <= 1.0e-12 and abs(values[-1] - 2.0 * math.pi) <= 1.0e-12:
        endpoint_residual = float(sparse.linalg.norm(matrices[0] - matrices[-1]) / max(sparse.linalg.norm(matrices[0]), 1.0))
    min_record = min(records, key=lambda row: row["minimum_positive_energy"])
    return {
        "direction": direction,
        "angles": values.tolist(),
        "records": records,
        "minimum_positive_energy_over_scan": min_record["minimum_positive_energy"],
        "minimum_gap_angle": min_record["twist_angle"],
        "maximum_positive_energy_over_scan": max(row["minimum_positive_energy"] for row in records),
        "zero_crossing_samples": [row["twist_angle"] for row in records if row["near_zero_count"] > 0],
        "two_pi_periodicity_relative_residual": endpoint_residual,
        "twist_convention": "oriented seam hopping and p-wave pairing bonds both carry exp(i theta); pairing field otherwise fixed",
        "interpretation": "finite-size boundary-twist spectral sensitivity; not a quantized response or protection invariant",
    }


def finite_size_bott_scaling(
    sizes: Iterable[int] = (4, 6, 8, 10), *, hopping: float = 1.0,
    chemical_potential: float = -2.0, pairing: complex = 0.5,
    disorder_amplitude: float = 0.0, seeds: Iterable[int] = (11, 29, 47),
) -> dict:
    """Compute finite-size Bott/gap data for square periodic systems.

    With zero disorder, one sample is calculated per size. With disorder,
    each supplied seed is retained as an independent finite realization.
    No extrapolated thermodynamic invariant is silently produced.
    """
    size_values = list(sizes)
    if not size_values or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) < 3
        for v in size_values
    ):
        raise ClassDAnalysisError("sizes must be a non-empty iterable of integers >= 3")
    disorder = float(disorder_amplitude)
    if not math.isfinite(disorder) or disorder < 0:
        raise ClassDAnalysisError("disorder_amplitude must be finite and non-negative")
    seed_values = list(seeds)
    if disorder > 0 and not seed_values:
        raise ClassDAnalysisError("at least one seed is required for a disordered scaling run")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in seed_values):
        raise ClassDAnalysisError("seeds must be integers")
    rows = []
    summaries = []
    for size in size_values:
        active_seeds = [None] if disorder == 0 else seed_values
        per_size = []
        for seed in active_seeds:
            model = chiral_pwave_square_lattice(
                int(size), int(size), hopping=hopping,
                chemical_potential=chemical_potential, pairing=pairing,
                boundary="periodic", disorder_amplitude=disorder,
                disorder_seed=None if seed is None else int(seed),
            )
            from qalc_superconducting_topology import bdg_bott_index
            result = bdg_bott_index(model.hamiltonian, model.coordinates, int(size), int(size))
            row = {
                "linear_size": int(size), "n_sites": int(size) ** 2,
                "bdg_dimension": 2 * int(size) ** 2,
                "disorder_amplitude": disorder, "seed": seed,
                "bott_index": result.index, "bott_defined": bool(result.defined),
                "occupied_unoccupied_gap": float(result.occupied_gap),
                "minimum_positive_energy": float(result.occupied_gap / 2.0),
                "reason": result.reason,
            }
            rows.append(row)
            per_size.append(row)
        gaps = [r["minimum_positive_energy"] for r in per_size if r["bott_defined"]]
        indices = [r["bott_index"] for r in per_size if r["bott_defined"]]
        summaries.append({
            "linear_size": int(size), "sample_count": len(per_size),
            "defined_fraction": float(len(indices) / len(per_size)),
            "bott_indices": indices,
            "index_mode": int(max(set(indices), key=indices.count)) if indices else None,
            "index_mode_fraction": float(max(indices.count(v) for v in set(indices)) / len(indices)) if indices else None,
            "minimum_positive_energy_min": float(min(gaps)) if gaps else None,
            "minimum_positive_energy_median": float(np.median(gaps)) if gaps else None,
        })
    return {
        "records": rows,
        "size_summaries": summaries,
        "model": "square-lattice spinless chiral p-wave class-D BdG",
        "interpretation": "finite-size scaling data only; no thermodynamic extrapolation is asserted",
    }


def disorder_class_d_sweep(
    amplitudes: Iterable[float] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
    seeds: Iterable[int] = (11, 29, 47), *, nx: int = 8, ny: int = 8,
    hopping: float = 1.0, chemical_potential: float = -2.0,
    pairing: complex = 0.5, localization_states: int = 8,
) -> dict:
    """Scan disorder with Bott, spectral-gap, and near-zero IPR diagnostics."""
    from qalc_superconducting_topology import bdg_bott_index
    seed_values = list(seeds)
    if not seed_values:
        raise ClassDAnalysisError("seeds must not be empty")
    rows = []
    for amplitude in amplitudes:
        w = float(amplitude)
        if not math.isfinite(w) or w < 0:
            raise ClassDAnalysisError("disorder amplitudes must be finite and non-negative")
        for seed in seed_values:
            model = chiral_pwave_square_lattice(
                nx, ny, hopping=hopping, chemical_potential=chemical_potential,
                pairing=pairing, boundary="periodic", disorder_amplitude=w,
                disorder_seed=int(seed),
            )
            bott = bdg_bott_index(model.hamiltonian, model.coordinates, nx, ny)
            loc = bdg_near_zero_localization(model.hamiltonian, max_states=localization_states)
            rows.append({
                "disorder_amplitude": w, "seed": int(seed),
                "bott_index": bott.index, "bott_defined": bool(bott.defined),
                "occupied_unoccupied_gap": float(bott.occupied_gap),
                "minimum_positive_energy": float(bott.occupied_gap / 2.0),
                "bott_reason": bott.reason,
                "mean_near_zero_ipr": loc["mean_ipr"],
                "mean_near_zero_participation_sites": loc["mean_participation_sites"],
                "mean_ipr_times_n_sites": loc["mean_ipr_times_n_sites"],
                "localization_state_count": loc["state_count"],
            })
    grouped = []
    for w in sorted({r["disorder_amplitude"] for r in rows}):
        group = [r for r in rows if r["disorder_amplitude"] == w]
        defined = [r for r in group if r["bott_defined"]]
        indices = [r["bott_index"] for r in defined]
        gaps = [r["minimum_positive_energy"] for r in group]
        iprs = [r["mean_near_zero_ipr"] for r in group if r["mean_near_zero_ipr"] is not None]
        grouped.append({
            "disorder_amplitude": w, "sample_count": len(group),
            "defined_fraction": len(defined) / len(group),
            "topological_index_fraction": sum(v == 1 for v in indices) / len(group),
            "bott_indices": indices,
            "minimum_positive_energy_min": float(min(gaps)) if gaps else None,
            "minimum_positive_energy_median": float(np.median(gaps)) if gaps else None,
            "mean_near_zero_ipr": float(np.mean(iprs)) if iprs else None,
        })
    return {
        "records": rows, "disorder_summaries": grouped,
        "interpretation": (
            "Bott/gap results are finite-size topology diagnostics; IPR is only a localization proxy. "
            "Neither an IPR trend nor a nonzero spectral gap alone establishes a thermodynamic mobility gap."
        ),
    }
