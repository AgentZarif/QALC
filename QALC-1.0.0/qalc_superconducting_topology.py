"""Two-dimensional class-D BdG benchmarks and finite-system diagnostics.

The model is a spinless square-lattice chiral p-wave superconductor.  Its
real-space pairing is antisymmetric and uses the explicit oriented-bond
convention Delta[r,r+x]=Delta and Delta[r,r+y]=1j*Delta.  The BdG matrix is
assembled by :func:`qalc_bdg.bdg_hamiltonian`, so particle-hole symmetry is
checked in the same particle-first Nambu convention as QALC 0.8.5/0.8.6.

This module provides (i) a clean Bloch Chern calculation using the existing
Fukui-Hatsugai-Suzuki implementation, (ii) real-space Bott and open-flake
Bianco--Resta diagnostics for BdG projectors, (iii) subgap edge-weight
analysis, and (iv) scalar-disorder support.  Edge weight is not a calculation
of a chiral edge dispersion or a proof of protected Majorana modes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

from qalc_bdg import (
    BdGError,
    _as_csr,
    _finite_complex,
    _finite_real,
    bdg_hamiltonian,
    particle_hole_residual,
)


class SuperconductingTopologyError(ValueError):
    """Raised for invalid two-dimensional superconducting model requests."""


def chiral_pwave_bloch_hamiltonian(
    kx: float,
    ky: float,
    *,
    hopping: float = 1.0,
    chemical_potential: float = -2.0,
    pairing: complex = 0.5,
) -> np.ndarray:
    """Return the 2x2 Bloch BdG matrix for square-lattice ``p_x + i p_y``.

    The oriented real-space pair amplitudes are Delta_x=pairing and
    Delta_y=1j*pairing.  With the QALC particle-first convention this gives
    Delta(k)=2j*Delta*sin(kx)-2*Delta*sin(ky), and
    H(k)=[[xi, Delta(k)],[Delta(k).conj(),-xi]].
    """
    x = _finite_real(kx, "kx")
    y = _finite_real(ky, "ky")
    t = _finite_real(hopping, "hopping")
    mu = _finite_real(chemical_potential, "chemical_potential")
    delta = _finite_complex(pairing, "pairing")
    xi = -2.0 * t * (math.cos(x) + math.cos(y)) - mu
    delta_k = 2.0j * delta * math.sin(x) - 2.0 * delta * math.sin(y)
    return np.asarray([[xi, delta_k], [delta_k.conjugate(), -xi]], dtype=np.complex128)


@dataclass(frozen=True)
class SquareBdGModel:
    """A finite square-lattice BdG model and its physical site coordinates."""

    hamiltonian: sparse.csr_matrix
    normal_hamiltonian: sparse.csr_matrix
    pairing_matrix: sparse.csr_matrix
    coordinates: np.ndarray
    nx: int
    ny: int
    boundary: str
    hopping: float
    chemical_potential: float
    pairing: complex
    disorder_amplitude: float
    disorder_seed: int | None
    twist_x: float = 0.0
    twist_y: float = 0.0

    @property
    def n_sites(self) -> int:
        return self.nx * self.ny

    @property
    def bdg_dimension(self) -> int:
        return 2 * self.n_sites

    def metadata(self) -> dict:
        return {
            "model": "spinless_square_lattice_chiral_p_wave",
            "nx": self.nx,
            "ny": self.ny,
            "n_sites": self.n_sites,
            "bdg_dimension": self.bdg_dimension,
            "boundary": self.boundary,
            "hopping": self.hopping,
            "chemical_potential": self.chemical_potential,
            "pairing": {"real": self.pairing.real, "imag": self.pairing.imag},
            "pairing_chirality": "p_x + i p_y",
            "disorder_amplitude_uniform_half_width": self.disorder_amplitude,
            "disorder_seed": self.disorder_seed,
            "boundary_twist_x_radians": self.twist_x,
            "boundary_twist_y_radians": self.twist_y,
            "twist_convention": "oriented seam hopping and pairing bonds carry exp(i*theta); reverse normal hopping is conjugated",
            "nambu_convention": "particle-first; H=[[h,Delta],[-Delta.conj(),-h.conj()]]",
        }


def chiral_pwave_square_lattice(
    nx: int,
    ny: int,
    *,
    hopping: float = 1.0,
    chemical_potential: float = -2.0,
    pairing: complex = 0.5,
    boundary: Literal["open", "periodic"] = "open",
    disorder_amplitude: float = 0.0,
    disorder_seed: int | None = None,
    twist_x: float = 0.0,
    twist_y: float = 0.0,
) -> SquareBdGModel:
    """Build a sparse 2D spinless chiral p-wave BdG Hamiltonian.

    ``disorder_amplitude=W`` draws an independent real onsite shift uniformly
    from ``[-W,+W]`` using ``disorder_seed``.  The onsite disorder is a scalar
    potential and is included in the electron Hamiltonian before BdG doubling;
    therefore the particle-hole constraint is retained exactly.

    Periodic dimensions must be at least three to avoid ambiguous parallel
    bonds in the square graph representation.
    """
    for value, name in ((nx, "nx"), (ny, "ny")):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 2:
            raise SuperconductingTopologyError(f"{name} must be an integer >= 2")
    nx, ny = int(nx), int(ny)
    if boundary not in {"open", "periodic"}:
        raise SuperconductingTopologyError("boundary must be 'open' or 'periodic'")
    if boundary == "periodic" and min(nx, ny) < 3:
        raise SuperconductingTopologyError("periodic square dimensions must both be >= 3")
    t = _finite_real(hopping, "hopping")
    mu = _finite_real(chemical_potential, "chemical_potential")
    delta = _finite_complex(pairing, "pairing")
    disorder = _finite_real(disorder_amplitude, "disorder_amplitude")
    theta_x = _finite_real(twist_x, "twist_x")
    theta_y = _finite_real(twist_y, "twist_y")
    if boundary == "open" and (abs(theta_x) > 1e-14 or abs(theta_y) > 1e-14):
        raise SuperconductingTopologyError("nonzero boundary twists require periodic boundary conditions")
    if disorder < 0:
        raise SuperconductingTopologyError("disorder_amplitude must be non-negative")
    if disorder_seed is not None and (isinstance(disorder_seed, bool) or not isinstance(disorder_seed, (int, np.integer))):
        raise SuperconductingTopologyError("disorder_seed must be an integer or None")

    n = nx * ny
    index = lambda x, y: y * nx + x
    coordinates = np.asarray([(float(x), float(y)) for y in range(ny) for x in range(nx)], dtype=np.float64)
    onsite = np.zeros(n, dtype=np.float64)
    if disorder > 0.0:
        rng = np.random.default_rng(None if disorder_seed is None else int(disorder_seed))
        onsite = rng.uniform(-disorder, disorder, size=n)

    h_rows = list(range(n))
    h_cols = list(range(n))
    h_data = [complex(-mu + onsite[i]) for i in range(n)]
    d_rows: list[int] = []
    d_cols: list[int] = []
    d_data: list[complex] = []

    for y in range(ny):
        for x in range(nx):
            i = index(x, y)
            neighbours: list[tuple[int, complex, complex]] = []
            if x + 1 < nx:
                neighbours.append((index(x + 1, y), delta, 1.0 + 0.0j))
            elif boundary == "periodic":
                seam = complex(np.exp(1.0j * theta_x))
                neighbours.append((index(0, y), delta, seam))
            if y + 1 < ny:
                neighbours.append((index(x, y + 1), 1.0j * delta, 1.0 + 0.0j))
            elif boundary == "periodic":
                seam = complex(np.exp(1.0j * theta_y))
                neighbours.append((index(x, 0), 1.0j * delta, seam))
            for j, pair_amp, seam_phase in neighbours:
                # The same oriented U(1) seam phase is applied to the normal
                # hopping and the crossed p-wave pair bond. The reverse normal
                # link is conjugated; the reverse pair amplitude is antisymmetric.
                h_forward = complex(-t) * seam_phase
                pair_forward = pair_amp * seam_phase
                h_rows.extend((i, j))
                h_cols.extend((j, i))
                h_data.extend((h_forward, h_forward.conjugate()))
                d_rows.extend((i, j))
                d_cols.extend((j, i))
                d_data.extend((pair_forward, -pair_forward))

    normal = sparse.coo_matrix((h_data, (h_rows, h_cols)), shape=(n, n), dtype=np.complex128).tocsr()
    pairing_matrix = sparse.coo_matrix(
        (np.asarray(d_data, dtype=np.complex128), (d_rows, d_cols)),
        shape=(n, n), dtype=np.complex128,
    ).tocsr()
    matrix = bdg_hamiltonian(normal, pairing_matrix)
    return SquareBdGModel(
        hamiltonian=matrix,
        normal_hamiltonian=normal,
        pairing_matrix=pairing_matrix,
        coordinates=coordinates,
        nx=nx,
        ny=ny,
        boundary=boundary,
        hopping=t,
        chemical_potential=mu,
        pairing=delta,
        disorder_amplitude=disorder,
        disorder_seed=None if disorder_seed is None else int(disorder_seed),
        twist_x=theta_x,
        twist_y=theta_y,
    )


def chiral_pwave_bulk_topology(
    *,
    hopping: float = 1.0,
    chemical_potential: float = -2.0,
    pairing: complex = 0.5,
    mesh_size: int = 41,
) -> dict:
    """Compute clean bulk Chern number and direct BdG gap on a momentum mesh."""
    from topology import bloch_chern_fhs

    t = _finite_real(hopping, "hopping")
    mu = _finite_real(chemical_potential, "chemical_potential")
    delta = _finite_complex(pairing, "pairing")
    if abs(delta) == 0.0:
        raise SuperconductingTopologyError("a nonzero pairing amplitude is required for the chiral p-wave phase")
    # The p-wave vector vanishes at the four particle-hole-invariant momenta.
    # A momentum mesh can miss a transition point (notably mu=0 for odd meshes),
    # so detect the exact analytic gap-closing surfaces before running FHS.
    critical_values = (-4.0 * t, 0.0, 4.0 * t)
    critical_tolerance = 1.0e-10 * max(1.0, abs(t), abs(mu))
    if any(abs(mu - critical) <= critical_tolerance for critical in critical_values):
        raise SuperconductingTopologyError(
            "bulk topology undefined: the analytic p-wave gap closes at this chemical potential"
        )
    try:
        chern, direct_gap, raw = bloch_chern_fhs(
            lambda kx, ky: chiral_pwave_bloch_hamiltonian(
                kx, ky, hopping=t, chemical_potential=mu, pairing=delta
            ),
            mesh_size=mesh_size,
        )
    except (ValueError, FloatingPointError) as exc:
        raise SuperconductingTopologyError(f"bulk topology undefined: {exc}") from exc
    return {
        "chern_number": int(chern),
        "raw_chern": float(raw),
        "minimum_direct_band_gap": float(direct_gap),
        "minimum_positive_quasiparticle_energy": float(direct_gap / 2.0),
        "mesh_size": int(mesh_size),
        "method": "Fukui-Hatsugai-Suzuki occupied-band lattice gauge calculation",
        "scope": "clean translationally invariant 2D spinless class-D BdG model",
    }


def bdg_bott_index(
    bdg_matrix,
    coordinates,
    nx: int,
    ny: int,
    *,
    fermi_energy: float = 0.0,
    **tolerances,
):
    """Compute the periodic real-space Bott index of a BdG Hamiltonian.

    Each physical site coordinate is duplicated for its particle and hole
    basis state.  The topology module then constructs the occupied BdG
    projector below ``fermi_energy``.  Only periodic tori should be supplied.
    """
    from topology import bott_index

    matrix = _as_csr(bdg_matrix, "bdg_matrix")
    coords = np.asarray(coordinates, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2 or not np.all(np.isfinite(coords)):
        raise SuperconductingTopologyError("coordinates must be a finite (n_sites, 2) array")
    if matrix.shape != (2 * len(coords), 2 * len(coords)):
        raise SuperconductingTopologyError("BdG matrix dimension must be twice the physical site count")
    doubled_coordinates = np.vstack((coords, coords))
    return bott_index(
        matrix, doubled_coordinates, nx, ny, fermi_energy=fermi_energy, **tolerances
    )


def bdg_local_chern_marker(
    bdg_matrix,
    coordinates,
    nx: int,
    ny: int,
    *,
    trim_cells: int = 2,
    fermi_energy: float = 0.0,
) -> dict:
    """Compute an open-flake BdG local Chern marker and per-site aggregation.

    The raw marker has one value per Nambu basis vector.  Particle and hole
    contributions are summed at each physical site before a bulk-cell average
    is reported.  This is an open-boundary marker, not the periodic Bott index.
    """
    from topology import bianco_resta_local_chern_marker, bulk_average_marker

    matrix = _as_csr(bdg_matrix, "bdg_matrix")
    coords = np.asarray(coordinates, dtype=np.float64)
    if coords.ndim != 2 or coords.shape != (int(nx) * int(ny), 2) or not np.all(np.isfinite(coords)):
        raise SuperconductingTopologyError("coordinates must have shape (nx*ny, 2) and be finite")
    if matrix.shape != (2 * len(coords), 2 * len(coords)):
        raise SuperconductingTopologyError("BdG matrix dimension must be twice the physical site count")
    raw = bianco_resta_local_chern_marker(
        matrix, np.vstack((coords, coords)), fermi_energy=fermi_energy
    )
    site_marker = np.asarray(raw.marker[: len(coords)] + raw.marker[len(coords) :], dtype=np.float64)
    average = bulk_average_marker(site_marker, coords, int(nx), int(ny), trim_cells=trim_cells)
    return {
        "site_marker": site_marker,
        "bulk_average": float(average),
        "occupied_gap": float(raw.occupied_gap),
        "total_marker": float(np.sum(site_marker)),
        "trim_cells": int(trim_cells),
        "boundary_condition": "open finite flake",
        "formula": "particle+hole sum of Bianco-Resta -(4*pi)*Im diag(P X (I-P) Y P)",
        "interpretation": "finite-size bulk marker estimate; converges with size and bulk selection",
    }


def bdg_subgap_edge_diagnostics(
    bdg_matrix,
    coordinates,
    bulk_gap: float,
    *,
    edge_width: float = 1.0,
    in_gap_tolerance: float = 1.0e-8,
    dense_limit: int = 768,
    sparse_eigenpairs: int = 96,
) -> dict:
    """Measure boundary weight of finite-flake eigenstates inside the bulk gap.

    This detects in-gap states and their geometric boundary concentration.
    It does not determine propagation direction, spectral flow, or a Majorana
    invariant.  For larger matrices, only the requested eigenpairs nearest zero
    are inspected and the result is flagged as potentially truncated.
    """
    matrix = _as_csr(bdg_matrix, "bdg_matrix")
    if matrix.shape[0] % 2:
        raise SuperconductingTopologyError("BdG matrix dimension must be even")
    n = matrix.shape[0] // 2
    coords = np.asarray(coordinates, dtype=np.float64)
    if coords.shape != (n, 2) or not np.all(np.isfinite(coords)):
        raise SuperconductingTopologyError("coordinates must have shape (n_sites, 2) and be finite")
    gap = _finite_real(bulk_gap, "bulk_gap")
    width = _finite_real(edge_width, "edge_width")
    tol = _finite_real(in_gap_tolerance, "in_gap_tolerance")
    if gap <= 0 or width <= 0 or tol < 0:
        raise SuperconductingTopologyError("bulk_gap and edge_width must be positive; tolerance non-negative")
    hermiticity = float(sparse.linalg.norm(matrix - matrix.getH()) / max(sparse.linalg.norm(matrix), 1e-300))
    if hermiticity > 1e-10:
        raise SuperconductingTopologyError("BdG matrix must be Hermitian")
    ph_res = particle_hole_residual(matrix)
    if ph_res > 1e-10:
        raise SuperconductingTopologyError("BdG matrix violates particle-hole symmetry")

    dim = matrix.shape[0]
    truncated = dim > int(dense_limit)
    if not truncated:
        energies, vectors = eigh(matrix.toarray(), check_finite=True)
    else:
        count = min(int(sparse_eigenpairs), dim - 2)
        if count < 2:
            raise SuperconductingTopologyError("sparse_eigenpairs must be at least two")
        energies, vectors = eigsh(matrix, k=count, sigma=0.0, which="LM")
        order = np.argsort(energies)
        energies, vectors = energies[order], vectors[:, order]
    xmin, xmax = float(coords[:, 0].min()), float(coords[:, 0].max())
    ymin, ymax = float(coords[:, 1].min()), float(coords[:, 1].max())
    is_edge = (
        (coords[:, 0] <= xmin + width) | (coords[:, 0] >= xmax - width)
        | (coords[:, 1] <= ymin + width) | (coords[:, 1] >= ymax - width)
    )
    states = []
    for j, energy in enumerate(energies):
        if abs(float(energy)) >= gap - tol:
            continue
        vector = vectors[:, j]
        site_weight = np.abs(vector[:n]) ** 2 + np.abs(vector[n:]) ** 2
        site_weight /= max(float(np.sum(site_weight)), 1e-300)
        edge_weight = float(np.sum(site_weight[is_edge]))
        states.append({
            "energy": float(energy),
            "absolute_energy": abs(float(energy)),
            "edge_weight": edge_weight,
            "bulk_weight": float(1.0 - edge_weight),
        })
    return {
        "bdg_dimension": int(dim),
        "bulk_gap_half_width": float(gap),
        "in_gap_state_count": len(states),
        "mean_edge_weight": float(np.mean([s["edge_weight"] for s in states])) if states else None,
        "max_edge_weight": float(max((s["edge_weight"] for s in states), default=0.0)),
        "states": states,
        "spectrum_truncated_to_near_zero": bool(truncated),
        "particle_hole_relative_residual": float(ph_res),
        "interpretation": "subgap energy and boundary localization only; no directionality or protection claim",
    }
