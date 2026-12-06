"""Geometry and standard model-building tools for QALC.

The module provides finite simple-graph geometries, a transparent
single-orbital tight-binding constructor, and basis-aware block builders.  It
is intentionally independent of any particular solver or topology diagnostic.

Convention: for an oriented geometry edge (i, j), ``hopping_term`` writes
H[i, j] = amplitude and H[j, i] = conjugate(amplitude).  Thus a conventional
real nearest-neighbour hopping -t is requested with ``amplitude=-t``.
Parallel edges and self-loops are not represented by GraphGeometry; use a
richer basis/model implementation when those are physically required.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

from qalc_hamiltonian import Hamiltonian, HamiltonianError, HamiltonianTerm
from qalc_basis import SiteBasis


class GeometryError(ValueError):
    """Raised when a finite graph or lattice geometry is malformed."""


def _finite_positive_scalar(value: float, label: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise GeometryError(f"{label} must be a finite positive number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryError(f"{label} must be a finite positive number") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise GeometryError(f"{label} must be a finite positive number")
    return result


@dataclass(frozen=True, init=False)
class GraphGeometry:
    """Immutable finite simple graph with optional embedded coordinates.

    Edges are oriented pairs.  Reversing an edge changes the phase convention
    for its associated complex hopping amplitude, but not the undirected
    connectivity.  The stored edge list is sorted by its undirected key while
    retaining each edge's original orientation.
    """

    _positions: NDArray[np.float64]
    _edges: NDArray[np.int64]

    def __init__(self, positions: ArrayLike, edges: ArrayLike) -> None:
        try:
            raw_coords = np.asarray(positions)
            if np.iscomplexobj(raw_coords):
                raise GeometryError("positions must be real-valued")
            coords = np.asarray(raw_coords, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise GeometryError("positions must be a finite real-valued array") from exc
        if coords.ndim != 2 or coords.shape[0] < 1 or coords.shape[1] < 1:
            raise GeometryError("positions must have shape (n_sites, spatial_dimension) with nonzero sizes")
        if not bool(np.all(np.isfinite(coords))):
            raise GeometryError("positions must contain only finite coordinates")

        raw_edges = np.asarray(edges)
        if raw_edges.size == 0:
            raw_edges = np.empty((0, 2), dtype=np.int64)
        if raw_edges.ndim != 2 or raw_edges.shape[1] != 2:
            raise GeometryError("edges must have shape (n_edges, 2)")
        if not np.issubdtype(raw_edges.dtype, np.integer):
            raise GeometryError("edge indices must be integers")
        edge_array = np.asarray(raw_edges, dtype=np.int64)
        n_sites = int(coords.shape[0])

        normalized: list[tuple[int, int, int]] = []
        seen: set[tuple[int, int]] = set()
        for i_raw, j_raw in edge_array:
            i, j = int(i_raw), int(j_raw)
            if i < 0 or j < 0 or i >= n_sites or j >= n_sites:
                raise GeometryError(f"edge ({i}, {j}) contains an out-of-range site index")
            if i == j:
                raise GeometryError("self-loops are not supported by GraphGeometry")
            key = (min(i, j), max(i, j))
            if key in seen:
                raise GeometryError(f"duplicate undirected edge {key}; parallel edges are not supported")
            seen.add(key)
            normalized.append((key[0], key[1], 0 if i < j else 1))
        normalized.sort(key=lambda item: (item[0], item[1]))
        oriented_edges = [
            (low, high) if direction == 0 else (high, low)
            for low, high, direction in normalized
        ]
        edge_array = np.asarray(oriented_edges, dtype=np.int64).reshape((-1, 2))

        coords = np.array(coords, dtype=np.float64, copy=True)
        coords.setflags(write=False)
        edge_array.setflags(write=False)
        object.__setattr__(self, "_positions", coords)
        object.__setattr__(self, "_edges", edge_array)

    @property
    def n_sites(self) -> int:
        return int(self._positions.shape[0])

    @property
    def spatial_dimension(self) -> int:
        return int(self._positions.shape[1])

    @property
    def n_edges(self) -> int:
        return int(self._edges.shape[0])

    @property
    def positions(self) -> NDArray[np.float64]:
        """Return a copy of site coordinates, shape (n_sites, dimension)."""
        return self._positions.copy()

    @property
    def edges(self) -> NDArray[np.int64]:
        """Return a copy of oriented undirected-connectivity edges."""
        return self._edges.copy()

    @property
    def edge_vectors(self) -> NDArray[np.float64]:
        """Return displacement vectors following the stored edge orientation."""
        if self.n_edges == 0:
            return np.empty((0, self.spatial_dimension), dtype=np.float64)
        return self._positions[self._edges[:, 1]] - self._positions[self._edges[:, 0]]

    @classmethod
    def from_edges(
        cls,
        n_sites: int,
        edges: ArrayLike,
        *,
        positions: ArrayLike | None = None,
    ) -> "GraphGeometry":
        """Construct a graph, using zero-dimensional labels if positions are omitted."""
        if isinstance(n_sites, (bool, np.bool_)) or not isinstance(n_sites, (int, np.integer)) or n_sites < 1:
            raise GeometryError("n_sites must be a positive integer")
        if positions is None:
            positions = np.zeros((int(n_sites), 1), dtype=np.float64)
        coords = np.asarray(positions)
        if coords.ndim != 2 or coords.shape[0] != int(n_sites):
            raise GeometryError("positions must contain exactly n_sites rows")
        return cls(coords, edges)


def rectangular_lattice(
    shape: Sequence[int],
    *,
    spacing: float | Sequence[float] = 1.0,
    periodic: bool | Sequence[bool] = False,
) -> GraphGeometry:
    """Create a finite 1D, 2D, or 3D rectangular nearest-neighbour lattice.

    ``shape`` gives the number of sites along each axis.  Periodic boundaries
    are selected per axis.  A periodic axis must contain at least three sites:
    smaller rings require explicit parallel-bond or self-loop conventions and
    are deliberately rejected rather than silently misrepresented.
    """
    try:
        dimensions = tuple(shape)
    except TypeError as exc:
        raise GeometryError("shape must be a sequence of positive integers") from exc
    if not 1 <= len(dimensions) <= 3:
        raise GeometryError("rectangular_lattice supports one, two, or three dimensions")
    clean_shape: list[int] = []
    for length in dimensions:
        if isinstance(length, (bool, np.bool_)) or not isinstance(length, (int, np.integer)) or length < 1:
            raise GeometryError("each lattice extent must be a positive integer")
        clean_shape.append(int(length))
    shape_tuple = tuple(clean_shape)

    if isinstance(spacing, (int, float, np.number)) and not isinstance(spacing, (bool, np.bool_)):
        spacings = (_finite_positive_scalar(spacing, "spacing"),) * len(shape_tuple)
    else:
        try:
            spacing_values = tuple(spacing)  # type: ignore[arg-type]
        except TypeError as exc:
            raise GeometryError("spacing must be a positive scalar or one value per axis") from exc
        if len(spacing_values) != len(shape_tuple):
            raise GeometryError("spacing sequence length must match spatial dimension")
        spacings = tuple(_finite_positive_scalar(v, "spacing") for v in spacing_values)

    if isinstance(periodic, (bool, np.bool_)):
        periodic_axes = (bool(periodic),) * len(shape_tuple)
    else:
        try:
            periodic_axes = tuple(periodic)
        except TypeError as exc:
            raise GeometryError("periodic must be a boolean or one boolean per axis") from exc
        if len(periodic_axes) != len(shape_tuple) or any(not isinstance(v, (bool, np.bool_)) for v in periodic_axes):
            raise GeometryError("periodic sequence must contain one boolean per axis")
        periodic_axes = tuple(bool(v) for v in periodic_axes)

    for axis, (length, is_periodic) in enumerate(zip(shape_tuple, periodic_axes)):
        if is_periodic and length < 3:
            raise GeometryError(
                f"periodic axis {axis} has length {length}; use at least 3 sites to avoid ambiguous self/parallel bonds"
            )

    coordinates = list(product(*(range(n) for n in shape_tuple)))
    positions = np.asarray(
        [[coordinate[axis] * spacings[axis] for axis in range(len(shape_tuple))] for coordinate in coordinates],
        dtype=np.float64,
    )
    index_of = {coordinate: index for index, coordinate in enumerate(coordinates)}
    edges: list[tuple[int, int]] = []
    for coordinate in coordinates:
        for axis, length in enumerate(shape_tuple):
            neighbour = list(coordinate)
            if coordinate[axis] + 1 < length:
                neighbour[axis] += 1
            elif periodic_axes[axis]:
                neighbour[axis] = 0
            else:
                continue
            edges.append((index_of[coordinate], index_of[tuple(neighbour)]))

    return GraphGeometry(positions, edges)


def chain_geometry(
    n_sites: int,
    *,
    spacing: float = 1.0,
    periodic: bool = False,
) -> GraphGeometry:
    """Create a one-dimensional nearest-neighbour chain."""
    return rectangular_lattice((n_sites,), spacing=spacing, periodic=periodic)


def onsite_term(values: complex | ArrayLike, n_sites: int, *, name: str = "onsite") -> HamiltonianTerm:
    """Build a diagonal onsite term from a scalar or one value per site."""
    if isinstance(n_sites, (bool, np.bool_)) or not isinstance(n_sites, (int, np.integer)) or n_sites < 1:
        raise HamiltonianError("n_sites must be a positive integer")
    if np.isscalar(values):
        try:
            diagonal = np.full(int(n_sites), complex(values), dtype=np.complex128)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HamiltonianError("onsite values must be finite numeric values") from exc
    else:
        try:
            diagonal = np.asarray(values, dtype=np.complex128)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HamiltonianError("onsite values must be numeric") from exc
        if diagonal.ndim != 1 or diagonal.size != int(n_sites):
            raise HamiltonianError("onsite values must be scalar or a one-dimensional array of length n_sites")
    if not bool(np.all(np.isfinite(diagonal))):
        raise HamiltonianError("onsite values must be finite")
    return HamiltonianTerm(name, sparse.diags(diagonal, format="csr"))


def hopping_term(
    geometry: GraphGeometry,
    amplitude: complex | ArrayLike = -1.0,
    *,
    name: str = "hopping",
) -> HamiltonianTerm:
    """Build Hermitian nearest-neighbour hopping on a graph.

    ``amplitude`` is either a scalar or one complex matrix element per stored
    oriented edge.  Complex amplitudes naturally encode link phases; the
    reverse matrix element is supplied by complex conjugation.
    """
    if not isinstance(geometry, GraphGeometry):
        raise TypeError("geometry must be a GraphGeometry")
    if np.isscalar(amplitude):
        try:
            amplitudes = np.full(geometry.n_edges, complex(amplitude), dtype=np.complex128)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HamiltonianError("hopping amplitude must be a finite scalar or edge array") from exc
    else:
        try:
            amplitudes = np.asarray(amplitude, dtype=np.complex128)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HamiltonianError("hopping amplitudes must be numeric") from exc
        if amplitudes.ndim != 1 or amplitudes.size != geometry.n_edges:
            raise HamiltonianError("hopping amplitudes must have one value per geometry edge")
    if not bool(np.all(np.isfinite(amplitudes))):
        raise HamiltonianError("hopping amplitudes must be finite")

    edges = geometry.edges
    if geometry.n_edges == 0:
        matrix = sparse.csr_matrix((geometry.n_sites, geometry.n_sites), dtype=np.complex128)
    else:
        rows = np.concatenate((edges[:, 0], edges[:, 1]))
        columns = np.concatenate((edges[:, 1], edges[:, 0]))
        data = np.concatenate((amplitudes, amplitudes.conjugate()))
        matrix = sparse.coo_matrix((data, (rows, columns)), shape=(geometry.n_sites, geometry.n_sites)).tocsr()
    return HamiltonianTerm(name, matrix)


def coordinate_operators(geometry: GraphGeometry) -> tuple[sparse.csr_matrix, ...]:
    """Return diagonal position operators, one for each spatial axis.

    The returned tuple contains sparse CSR matrices ``X_a`` with diagonal
    entries equal to the site coordinates along axis ``a``.  These are
    position observables in the site basis; their units are the same as the
    coordinates supplied to the geometry constructor.
    """
    if not isinstance(geometry, GraphGeometry):
        raise TypeError("geometry must be a GraphGeometry")
    coordinates = geometry.positions
    return tuple(
        sparse.diags(coordinates[:, axis], format="csr", dtype=np.float64)
        for axis in range(geometry.spatial_dimension)
    )


def onsite_block_term(
    basis: SiteBasis,
    blocks: ArrayLike,
    *,
    name: str = "onsite_blocks",
) -> HamiltonianTerm:
    """Build per-site internal-state onsite blocks.

    ``blocks`` may have shape ``(n_internal, n_internal)`` and be repeated at
    every site, or shape ``(n_sites, n_internal, n_internal)`` for site-varying
    local matrices.  Hermiticity is checked on the assembled Hamiltonian.
    """
    if not isinstance(basis, SiteBasis):
        raise TypeError("basis must be a SiteBasis")
    try:
        values = np.asarray(blocks, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HamiltonianError("onsite blocks must be numeric arrays") from exc
    expected = (basis.n_internal, basis.n_internal)
    if values.shape == expected:
        site_blocks = [values] * basis.n_sites
    elif values.shape == (basis.n_sites, *expected):
        site_blocks = [values[index] for index in range(basis.n_sites)]
    else:
        raise HamiltonianError(
            "onsite blocks must have shape (n_internal, n_internal) or "
            "(n_sites, n_internal, n_internal)"
        )
    if not bool(np.all(np.isfinite(values))):
        raise HamiltonianError("onsite blocks must contain only finite values")
    matrix = sparse.block_diag(site_blocks, format="csr", dtype=np.complex128)
    return HamiltonianTerm(name, matrix)


def hopping_block_term(
    geometry: GraphGeometry,
    basis: SiteBasis,
    blocks: ArrayLike,
    *,
    name: str = "hopping_blocks",
) -> HamiltonianTerm:
    """Build internal-state hopping blocks for every oriented geometry edge.

    ``blocks`` may be one ``(d, d)`` matrix repeated on all edges or an array
    with shape ``(n_edges, d, d)``.  For edge ``(i, j)``, the matrix block
    ``T`` is placed at H[i, j] and ``T†`` at H[j, i].
    """
    if not isinstance(geometry, GraphGeometry):
        raise TypeError("geometry must be a GraphGeometry")
    if not isinstance(basis, SiteBasis):
        raise TypeError("basis must be a SiteBasis")
    if geometry.n_sites != basis.n_sites:
        raise HamiltonianError("geometry site count must match basis site count")
    d = basis.n_internal
    try:
        values = np.asarray(blocks, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HamiltonianError("hopping blocks must be numeric arrays") from exc
    if values.shape == (d, d):
        edge_blocks = np.broadcast_to(values, (geometry.n_edges, d, d))
    elif values.shape == (geometry.n_edges, d, d):
        edge_blocks = values
    else:
        raise HamiltonianError(
            "hopping blocks must have shape (n_internal, n_internal) or "
            "(n_edges, n_internal, n_internal)"
        )
    if not bool(np.all(np.isfinite(edge_blocks))):
        raise HamiltonianError("hopping blocks must contain only finite values")

    if geometry.n_edges == 0:
        matrix = sparse.csr_matrix((basis.dimension, basis.dimension), dtype=np.complex128)
        return HamiltonianTerm(name, matrix)

    edge_array = geometry.edges
    local_rows = np.repeat(np.arange(d, dtype=np.int64), d)
    local_cols = np.tile(np.arange(d, dtype=np.int64), d)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    data: list[np.ndarray] = []
    for (site_i, site_j), block in zip(edge_array, edge_blocks):
        rows.append(int(site_i) * d + local_rows)
        cols.append(int(site_j) * d + local_cols)
        data.append(block.reshape(-1))
        rows.append(int(site_j) * d + local_rows)
        cols.append(int(site_i) * d + local_cols)
        data.append(block.conj().T.reshape(-1))

    matrix = sparse.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(basis.dimension, basis.dimension),
        dtype=np.complex128,
    ).tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return HamiltonianTerm(name, matrix)


def block_graph_hamiltonian(
    geometry: GraphGeometry,
    basis: SiteBasis,
    *,
    onsite_blocks: ArrayLike | None = None,
    hopping_blocks: ArrayLike | None = None,
    name: str = "block graph tight-binding model",
) -> Hamiltonian:
    """Construct a graph Hamiltonian with arbitrary local internal states.

    This is the basis-aware extension of ``graph_hamiltonian``.  The default
    onsite block is zero and the default hopping block is ``-I`` in internal
    space.  It supports orbital and spin degrees of freedom as basis labels;
    it does not automatically introduce spin-orbit coupling or interactions.
    """
    if not isinstance(geometry, GraphGeometry):
        raise TypeError("geometry must be a GraphGeometry")
    if not isinstance(basis, SiteBasis):
        raise TypeError("basis must be a SiteBasis")
    if geometry.n_sites != basis.n_sites:
        raise HamiltonianError("geometry site count must match basis site count")
    d = basis.n_internal
    onsite_values = np.zeros((d, d), dtype=np.complex128) if onsite_blocks is None else onsite_blocks
    hopping_values = -np.eye(d, dtype=np.complex128) if hopping_blocks is None else hopping_blocks
    model = Hamiltonian(basis.dimension, name=name)
    model.add_term(onsite_block_term(basis, onsite_values))
    model.add_term(hopping_block_term(geometry, basis, hopping_values))
    return model


def graph_hamiltonian(
    geometry: GraphGeometry,
    *,
    onsite: complex | ArrayLike = 0.0,
    hopping: complex | ArrayLike = -1.0,
    name: str = "graph tight-binding model",
) -> Hamiltonian:
    """Construct a single-orbital graph tight-binding Hamiltonian.

    This helper creates H = diag(onsite) + H_hopping.  It is a deliberately
    small model layer; spin, orbitals, pairing and interactions will be added
    through explicit basis-aware builders rather than hidden index assumptions.
    """
    if not isinstance(geometry, GraphGeometry):
        raise TypeError("geometry must be a GraphGeometry")
    model = Hamiltonian(geometry.n_sites, name=name)
    model.add_term(onsite_term(onsite, geometry.n_sites))
    model.add_term(hopping_term(geometry, hopping))
    return model
