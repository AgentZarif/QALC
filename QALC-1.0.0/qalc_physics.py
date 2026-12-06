"""Basis-aware physical one-particle operator terms for QALC.

This module adds explicitly defined Zeeman, Rashba, intrinsic spin-orbit, and
Peierls-phase hopping terms.  It deliberately works with finite graph models;
it is not a continuum discretizer or an interacting-electron solver.

Conventions
-----------
* Local spin pairs in :class:`qalc_basis.SiteBasis` are ordered (up, down).
* The electron Zeeman convention is H_Z = (g mu_B / 2) B . sigma.
  Here ``bohr_magneton`` is supplied in the energy/field units of the model
  (default eV/T), and magnetic-field components are in tesla by default.
* Rashba hopping on an oriented planar link i -> j is
  T_ij = i lambda_R (sigma_x d_y - sigma_y d_x), where d is the unit vector
  from i to j.  ``lambda_R`` therefore has energy units.
* Intrinsic SOC uses the supplied oriented-link chirality nu_ij = +/-1 and
  T_ij = i lambda_SO nu_ij sigma_z.  QALC does not infer honeycomb path
  chirality from an arbitrary graph; the caller must supply it.
* Peierls hopping is H_ij = T_ij exp[-i q integral_i^j A . dl / hbar].
  ``charge`` is the signed particle charge.  For electrons q = -e, so the
  exponent is +i e integral(A.dl)/hbar.  Coordinates and vector-potential
  values must use mutually consistent units.

All returned objects are ordinary Hermitian-capable ``HamiltonianTerm``
instances and can be composed with the general QALC Hamiltonian interface.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse

from qalc_basis import BasisError, SiteBasis
from qalc_hamiltonian import HamiltonianError, HamiltonianTerm
from qalc_modeling import GraphGeometry, hopping_block_term, onsite_block_term


VectorPotential = Callable[[np.ndarray], ArrayLike]

# Exact SI value of the Bohr magneton converted to eV/T.
BOHR_MAGNETON_EV_PER_T = 5.7883818060e-5
ELEMENTARY_CHARGE_C = 1.602176634e-19
HBAR_J_S = 1.054571817e-34


def _finite_real(value: float, label: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise HamiltonianError(f"{label} must be a finite real scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HamiltonianError(f"{label} must be a finite real scalar") from exc
    if not math.isfinite(result):
        raise HamiltonianError(f"{label} must be finite")
    return result


def _vector3(values: Sequence[float], label: str) -> np.ndarray:
    if isinstance(values, (str, bytes)):
        raise HamiltonianError(f"{label} must contain exactly three finite real values")
    try:
        raw = np.asarray(tuple(values))
        if np.iscomplexobj(raw):
            raise HamiltonianError(f"{label} must be real-valued")
        result = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HamiltonianError(f"{label} must contain exactly three finite real values") from exc
    if result.shape != (3,) or not bool(np.all(np.isfinite(result))):
        raise HamiltonianError(f"{label} must contain exactly three finite real values")
    return result


def _require_spin_basis(basis: SiteBasis) -> None:
    if not isinstance(basis, SiteBasis):
        raise TypeError("basis must be a SiteBasis")
    if not basis.spin_pairs:
        raise BasisError("this operation requires at least one declared spin pair")


def zeeman_term(
    basis: SiteBasis,
    magnetic_field: Sequence[float],
    *,
    g_factor: float = 2.0,
    bohr_magneton: float = BOHR_MAGNETON_EV_PER_T,
    name: str = "zeeman",
) -> HamiltonianTerm:
    """Build the onsite electron Zeeman term for every declared spin pair.

    The local spin block is ``(g mu_B / 2) * B.sigma``.  The same field and
    scalar g-factor are applied at every site and every declared orbital spin
    pair.  Use ``bohr_magneton`` in the energy/field units used by the model;
    the default assumes eV and tesla.
    """
    _require_spin_basis(basis)
    field = _vector3(magnetic_field, "magnetic_field")
    g = _finite_real(g_factor, "g_factor")
    mu_b = _finite_real(bohr_magneton, "bohr_magneton")
    if mu_b <= 0.0:
        raise HamiltonianError("bohr_magneton must be strictly positive")
    scale = 0.5 * g * mu_b
    bx, by, bz = field

    local = np.zeros((basis.n_internal, basis.n_internal), dtype=np.complex128)
    for up, down in basis.spin_pairs:
        local[up, up] += scale * bz
        local[down, down] -= scale * bz
        local[up, down] += scale * (bx - 1j * by)
        local[down, up] += scale * (bx + 1j * by)
    return onsite_block_term(basis, local, name=name)


def rashba_hopping_term(
    geometry: GraphGeometry,
    basis: SiteBasis,
    strength: float,
    *,
    name: str = "rashba_soc",
) -> HamiltonianTerm:
    """Build nearest-link Rashba hopping for a planar two-dimensional graph.

    For each stored oriented edge ``i -> j`` with unit displacement
    ``d=(dx,dy)``, the block is ``i*strength*(sigma_x*dy - sigma_y*dx)``.
    The reverse block is inserted as the Hermitian adjoint.  The edge
    orientation is therefore part of the sign convention.

    Coordinates may be expressed in any length unit because only the unit
    displacement enters.  The coupling ``strength`` has energy units.
    """
    if not isinstance(geometry, GraphGeometry):
        raise TypeError("geometry must be a GraphGeometry")
    _require_spin_basis(basis)
    if geometry.n_sites != basis.n_sites:
        raise HamiltonianError("geometry site count must match basis site count")
    if geometry.spatial_dimension != 2:
        raise HamiltonianError("Rashba term currently requires a planar 2D geometry")
    lam = _finite_real(strength, "Rashba strength")
    if geometry.n_edges == 0:
        return hopping_block_term(geometry, basis, np.zeros((basis.n_internal, basis.n_internal)), name=name)

    displacements = geometry.edge_vectors
    lengths = np.linalg.norm(displacements, axis=1)
    if not bool(np.all(np.isfinite(lengths))) or bool(np.any(lengths <= 0.0)):
        raise HamiltonianError("Rashba edges must have finite nonzero lengths")
    unit = displacements / lengths[:, None]
    blocks = np.zeros((geometry.n_edges, basis.n_internal, basis.n_internal), dtype=np.complex128)
    for edge_index, (dx, dy) in enumerate(unit):
        # i lambda (sigma_x dy - sigma_y dx)
        up_down = 1j * lam * dy - lam * dx
        down_up = 1j * lam * dy + lam * dx
        for up, down in basis.spin_pairs:
            blocks[edge_index, up, down] = up_down
            blocks[edge_index, down, up] = down_up
    return hopping_block_term(geometry, basis, blocks, name=name)


def intrinsic_soc_term(
    geometry: GraphGeometry,
    basis: SiteBasis,
    chirality: ArrayLike,
    strength: float,
    *,
    name: str = "intrinsic_soc",
) -> HamiltonianTerm:
    """Build Kane-Mele-form intrinsic SOC on caller-classified oriented links.

    ``chirality[e]`` must be +1 or -1 for each edge in the stored geometry.
    For a declared spin pair (up, down), the oriented hopping block is
    ``diag(+i lambda nu, -i lambda nu)``.  This is the conventional
    spin-conserving ``i lambda_SO nu_ij sigma_z`` structure.

    The graph's edges may represent second-neighbour links.  QALC deliberately
    does not guess ``nu_ij`` from connectivity: on a honeycomb lattice it
    depends on the intermediate path, which must be supplied by the modeler.
    """
    if not isinstance(geometry, GraphGeometry):
        raise TypeError("geometry must be a GraphGeometry")
    _require_spin_basis(basis)
    if geometry.n_sites != basis.n_sites:
        raise HamiltonianError("geometry site count must match basis site count")
    lam = _finite_real(strength, "intrinsic SOC strength")
    try:
        raw_signs = np.asarray(chirality)
        if np.iscomplexobj(raw_signs):
            raise HamiltonianError("chirality values must be real")
        signs = np.asarray(raw_signs, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HamiltonianError("chirality must be a finite array with one +/-1 value per edge") from exc
    if signs.shape != (geometry.n_edges,) or not bool(np.all(np.isfinite(signs))):
        raise HamiltonianError("chirality must have one finite value per geometry edge")
    if not bool(np.all(np.isin(signs, (-1.0, 1.0)))):
        raise HamiltonianError("each intrinsic-SOC chirality must be exactly -1 or +1")

    blocks = np.zeros((geometry.n_edges, basis.n_internal, basis.n_internal), dtype=np.complex128)
    for edge_index, nu in enumerate(signs):
        for up, down in basis.spin_pairs:
            blocks[edge_index, up, up] = 1j * lam * nu
            blocks[edge_index, down, down] = -1j * lam * nu
    return hopping_block_term(geometry, basis, blocks, name=name)


def peierls_hopping_term(
    geometry: GraphGeometry,
    basis: SiteBasis,
    hopping_blocks: ArrayLike,
    vector_potential: VectorPotential,
    *,
    charge: float = -ELEMENTARY_CHARGE_C,
    hbar: float = HBAR_J_S,
    quadrature_order: int = 8,
    name: str = "peierls_hopping",
) -> HamiltonianTerm:
    """Apply a straight-link Peierls phase to each oriented hopping block.

    The line integral is evaluated by Gauss-Legendre quadrature along the
    straight segment between site coordinates.  Coordinates and ``A`` must
    be in compatible units so that ``charge * integral(A.dl) / hbar`` is
    dimensionless.  For SI conventions use positions in metres, A in T*m,
    charge in coulombs, and hbar in J*s.  ``hopping_blocks`` follows the same
    shape conventions as :func:`qalc_modeling.hopping_block_term`.

    Gauge convention: ``H_ij = T_ij exp(-i q/hbar * integral_i^j A.dl)``.
    The stored edge orientation is respected; the reverse link is inserted
    as the adjoint.  The midpoint-free quadrature supports nonuniform fields.
    """
    if not isinstance(geometry, GraphGeometry):
        raise TypeError("geometry must be a GraphGeometry")
    if not isinstance(basis, SiteBasis):
        raise TypeError("basis must be a SiteBasis")
    if geometry.n_sites != basis.n_sites:
        raise HamiltonianError("geometry site count must match basis site count")
    if not callable(vector_potential):
        raise HamiltonianError("vector_potential must be callable")
    q = _finite_real(charge, "charge")
    hbar_value = _finite_real(hbar, "hbar")
    if hbar_value <= 0.0:
        raise HamiltonianError("hbar must be strictly positive")
    if isinstance(quadrature_order, (bool, np.bool_)) or not isinstance(quadrature_order, (int, np.integer)):
        raise HamiltonianError("quadrature_order must be an integer between 1 and 32")
    order = int(quadrature_order)
    if order < 1 or order > 32:
        raise HamiltonianError("quadrature_order must be an integer between 1 and 32")

    d = basis.n_internal
    try:
        values = np.asarray(hopping_blocks, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HamiltonianError("hopping_blocks must be a numeric matrix or edge-block array") from exc
    if values.shape == (d, d):
        edge_blocks = np.broadcast_to(values, (geometry.n_edges, d, d))
    elif values.shape == (geometry.n_edges, d, d):
        edge_blocks = values
    else:
        raise HamiltonianError(
            "hopping_blocks must have shape (n_internal, n_internal) or "
            "(n_edges, n_internal, n_internal)"
        )
    if not bool(np.all(np.isfinite(edge_blocks))):
        raise HamiltonianError("hopping_blocks must contain only finite values")

    positions = geometry.positions
    edges = geometry.edges
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes = 0.5 * (nodes + 1.0)  # [0, 1]
    weights = 0.5 * weights
    phased_blocks = np.empty_like(edge_blocks, dtype=np.complex128)

    for edge_index, (site_i, site_j) in enumerate(edges):
        start = positions[int(site_i)]
        displacement = positions[int(site_j)] - start
        integral = 0.0
        for node, weight in zip(nodes, weights):
            point = start + node * displacement
            try:
                raw_a = np.asarray(vector_potential(point.copy()))
                if np.iscomplexobj(raw_a):
                    raise HamiltonianError("vector_potential must be real-valued")
                a_value = np.asarray(raw_a, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise HamiltonianError("vector_potential must return one finite real component per spatial axis") from exc
            if a_value.shape != (geometry.spatial_dimension,) or not bool(np.all(np.isfinite(a_value))):
                raise HamiltonianError("vector_potential must return one finite real component per spatial axis")
            integral += float(weight) * float(np.dot(a_value, displacement))
        angle = -q * integral / hbar_value
        if not math.isfinite(angle):
            raise HamiltonianError("Peierls phase angle is non-finite")
        phased_blocks[edge_index] = edge_blocks[edge_index] * np.exp(1j * angle)

    return hopping_block_term(geometry, basis, phased_blocks, name=name)


def symmetric_gauge_vector_potential(magnetic_field: Sequence[float]) -> VectorPotential:
    """Return A(r)=1/2 B×r for a constant 3D field.

    For a 2D geometry, the returned vector contains the in-plane components
    of the 3D symmetric-gauge potential; only the perpendicular field
    component contributes to in-plane line integrals.  For a 3D geometry all
    three components are returned.
    """
    field = _vector3(magnetic_field, "magnetic_field")

    def vector_potential(position: np.ndarray) -> np.ndarray:
        point = np.asarray(position, dtype=np.float64)
        if point.shape == (2,):
            embedded = np.asarray([point[0], point[1], 0.0], dtype=np.float64)
            return 0.5 * np.cross(field, embedded)[:2]
        if point.shape == (3,):
            return 0.5 * np.cross(field, point)
        raise HamiltonianError("symmetric-gauge position must have two or three coordinates")

    return vector_potential
