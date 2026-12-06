"""QALC Stage 6: idealized Mackay icosahedral cluster geometry.

Units: hbar = 1, energies in eV, and lengths in lattice units.  The
icosahedral nearest-neighbor edge length is one lattice unit.  The magnetic
Peierls parameter is a dimensionless flux density in radians per lattice-area
unit under the convention q = hbar = 1.  No SI conversion is implicit.

The geometry is a concentric Mackay-style stack: shell s is a frequency-s
triangulation of the twenty flat faces of a regular icosahedron scaled by s,
with unit nearest-neighbor spacing on every triangular facet.  The central
atom is shell zero.  Shell s therefore contains 10 s^2 + 2 atoms, and the
whole cluster contains 1 + sum_{s=1}^n (10 s^2 + 2) atoms.

This is an ideal, unrelaxed geometric construction.  It is not a relaxed
molecular-dynamics structure and does not include material-specific distances.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, cKDTree
from scipy import sparse
from scipy.sparse.csgraph import connected_components


_FLOAT = np.float64
_COMPLEX = np.complex128
_INT = np.int64


def mackay_magic_number(order: int) -> int:
    """Return the closed-form atom count through Mackay shell ``order``."""
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        raise TypeError("order must be an integer")
    n = int(order)
    if n < 1:
        raise ValueError("order must be at least one")
    # The shell-count polynomial is the closed-form sum of 1 central atom and 10s^2+2 atoms per shell.
    numerator = 10 * n**3 + 15 * n**2 + 11 * n + 3
    return numerator // 3


def _icosahedron_vertices() -> NDArray[np.float64]:
    """Construct regular icosahedron vertices with edge length one."""
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    raw: list[tuple[float, float, float]] = []
    for sign_a in (-1.0, 1.0):
        for sign_b in (-golden, golden):
            raw.extend(((0.0, sign_a, sign_b),
                        (sign_a, sign_b, 0.0),
                        (sign_b, 0.0, sign_a)))
    # Unique vertices define the twelve corners of the regular icosahedron.
    vertices = np.unique(np.asarray(raw, dtype=_FLOAT), axis=0)
    # Every edge of this standard coordinate realization has length two before scaling.
    vertices *= 0.5
    if vertices.shape != (12, 3):
        raise AssertionError("regular icosahedron construction did not produce twelve vertices")

    # Align one fivefold vertex axis with the laboratory z direction for the orbital-field sweep.
    source_axis = vertices[0] / np.linalg.norm(vertices[0])
    target_axis = np.array([0.0, 0.0, 1.0], dtype=_FLOAT)
    rotation_axis = np.cross(source_axis, target_axis)
    sine_angle = float(np.linalg.norm(rotation_axis))
    cosine_angle = float(np.dot(source_axis, target_axis))
    if sine_angle > np.finfo(_FLOAT).eps:
        # Rodrigues' rotation maps the selected icosahedral vertex to the z-axis without changing lengths.
        skew = np.array([
            [0.0, -rotation_axis[2], rotation_axis[1]],
            [rotation_axis[2], 0.0, -rotation_axis[0]],
            [-rotation_axis[1], rotation_axis[0], 0.0],
        ], dtype=_FLOAT)
        rotation = (
            np.eye(3, dtype=_FLOAT)
            + skew
            + (skew @ skew) * ((1.0 - cosine_angle) / (sine_angle**2))
        )
        vertices = vertices @ rotation.T
    return vertices


def _quantized_key(point: NDArray[np.float64]) -> tuple[float, float, float]:
    """Create a stable key for points shared by adjacent triangular faces."""
    return tuple(float(value) for value in np.round(point, decimals=12))


def _icosahedral_shell(
    order: int,
    vertices: NDArray[np.float64],
    faces: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Generate one triangulated icosahedral shell and its facet-neighbor bonds."""
    point_by_key: dict[tuple[float, float, float], NDArray[np.float64]] = {}
    edge_keys: set[tuple[tuple[float, float, float], tuple[float, float, float]]] = set()

    for face in faces:
        # The three vertices define one flat triangular facet of the scaled icosahedron.
        face_vertices = vertices[face]
        local_keys: dict[tuple[int, int, int], tuple[float, float, float]] = {}

        for i in range(order + 1):
            for j in range(order + 1 - i):
                k = order - i - j
                # Integer barycentric weights place one atom at each unit-spaced triangular-grid point.
                point = i * face_vertices[0] + j * face_vertices[1] + k * face_vertices[2]
                key = _quantized_key(point)
                local_keys[(i, j, k)] = key
                point_by_key[key] = np.asarray(point, dtype=_FLOAT)

        for (i, j, k), key in local_keys.items():
            # These three positive lattice directions enumerate each triangular-grid edge once.
            candidate_neighbors = (
                (i - 1, j + 1, k),
                (i - 1, j, k + 1),
                (i, j - 1, k + 1),
            )
            for neighbor in candidate_neighbors:
                if min(neighbor) >= 0 and sum(neighbor) == order:
                    other_key = local_keys[neighbor]
                    if key != other_key:
                        edge_keys.add(tuple(sorted((key, other_key))))

    sorted_keys = sorted(point_by_key)
    key_to_index = {key: index for index, key in enumerate(sorted_keys)}
    points = np.asarray([point_by_key[key] for key in sorted_keys], dtype=_FLOAT)
    edges = np.asarray(
        sorted((key_to_index[first], key_to_index[second]) for first, second in edge_keys),
        dtype=_INT,
    )
    if points.shape[0] != 10 * order**2 + 2:
        raise AssertionError(
            f"shell {order} has {points.shape[0]} atoms; expected {10 * order**2 + 2}"
        )
    return points, edges


@dataclass(frozen=True)
class MackayIcosahedron:
    """Coordinates and graph connectivity for a finite Mackay-style icosahedron."""

    order: int
    coordinates: NDArray[np.float64]
    shell_index: NDArray[np.int64]
    edges: NDArray[np.int64]
    shell_counts: tuple[int, ...]
    metadata: dict[str, Any]

    @property
    def n_sites(self) -> int:
        return int(self.coordinates.shape[0])

    @property
    def surface_indices(self) -> NDArray[np.int64]:
        return np.flatnonzero(self.shell_index == self.order).astype(_INT)

    @property
    def radii(self) -> NDArray[np.float64]:
        # Euclidean distance from the cluster center is the radial coordinate of each atom.
        return np.linalg.norm(self.coordinates, axis=1).astype(_FLOAT)

    @property
    def edge_lengths(self) -> NDArray[np.float64]:
        # Bond lengths are measured directly between the connected atomic coordinates.
        displacement = self.coordinates[self.edges[:, 0]] - self.coordinates[self.edges[:, 1]]
        return np.linalg.norm(displacement, axis=1).astype(_FLOAT)

    @property
    def adjacency(self) -> sparse.csr_matrix:
        # Each undirected graph bond contributes one entry in each direction.
        row = np.concatenate((self.edges[:, 0], self.edges[:, 1]))
        col = np.concatenate((self.edges[:, 1], self.edges[:, 0]))
        values = np.ones(row.size, dtype=_FLOAT)
        return sparse.coo_matrix((values, (row, col)), shape=(self.n_sites, self.n_sites)).tocsr()

    @property
    def connected_component_count(self) -> int:
        # Graph connectivity is evaluated without assigning physical hopping amplitudes.
        return int(connected_components(self.adjacency, directed=False, return_labels=False))


def build_mackay_icosahedron(order: int) -> MackayIcosahedron:
    """Build a central atom plus ``order`` concentric icosahedral surface shells.

    Shell s has 10 s^2 + 2 sites.  Neighbor bonds include triangular-facet
    edges, nearest inter-shell links, and the twelve center-to-first-shell links.
    """
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        raise TypeError("order must be an integer")
    n = int(order)
    if n < 1:
        raise ValueError("order must be at least one")

    # The convex hull of the twelve standard vertices gives the twenty triangular facets.
    vertices = _icosahedron_vertices()
    hull = ConvexHull(vertices)
    faces = np.asarray(hull.simplices, dtype=_INT)
    if faces.shape != (20, 3):
        raise AssertionError("regular icosahedron must have twenty triangular faces")

    shell_points: list[NDArray[np.float64]] = []
    shell_edges: list[NDArray[np.int64]] = []
    for shell_order in range(1, n + 1):
        # Each shell is a unit-spaced triangular subdivision of the correspondingly scaled icosahedron.
        points, edges = _icosahedral_shell(shell_order, vertices, faces)
        shell_points.append(points)
        shell_edges.append(edges)

    # The central atom is at the origin and belongs to shell zero.
    coordinate_blocks = [np.zeros((1, 3), dtype=_FLOAT), *shell_points]
    coordinates = np.vstack(coordinate_blocks).astype(_FLOAT, copy=False)
    shell_blocks = [np.zeros(1, dtype=_INT)]
    for shell_order, points in enumerate(shell_points, start=1):
        shell_blocks.append(np.full(points.shape[0], shell_order, dtype=_INT))
    shell_index = np.concatenate(shell_blocks)

    # Shell offsets convert each shell-local site index into a cluster-global index.
    offsets: list[int] = []
    running_offset = 1
    for points in shell_points:
        offsets.append(running_offset)
        running_offset += int(points.shape[0])

    edge_set: set[tuple[int, int]] = set()
    for shell_number, local_edges in enumerate(shell_edges):
        # Facet-neighbor bonds remain within a single icosahedral shell.
        offset = offsets[shell_number]
        for first, second in local_edges:
            edge_set.add(tuple(sorted((offset + int(first), offset + int(second)))))

    # The central atom connects to all twelve vertices of the first icosahedral shell.
    for local_index in range(shell_points[0].shape[0]):
        edge_set.add((0, offsets[0] + local_index))

    for shell_number in range(n - 1):
        # The unit facet spacing fixes the geometric nearest-neighbor cutoff between adjacent shells.
        inner_points = shell_points[shell_number]
        outer_points = shell_points[shell_number + 1]
        inner_tree = cKDTree(inner_points)
        outer_tree = cKDTree(outer_points)
        cross_shell_pairs = inner_tree.sparse_distance_matrix(
            outer_tree,
            max_distance=1.0 + 1.0e-10,
            output_type="ndarray",
        )

        # Every inter-shell pair within one lattice spacing is retained, not just one arbitrary nearest match.
        for pair in cross_shell_pairs:
            inner_index = int(pair["i"])
            outer_index = int(pair["j"])
            edge_set.add(tuple(sorted((
                offsets[shell_number] + inner_index,
                offsets[shell_number + 1] + outer_index,
            ))))

    edges = np.asarray(sorted(edge_set), dtype=_INT)
    counts = tuple([1] + [int(points.shape[0]) for points in shell_points])
    expected_count = mackay_magic_number(n)
    if coordinates.shape[0] != expected_count:
        raise AssertionError(
            f"cluster has {coordinates.shape[0]} atoms; closed-form count is {expected_count}"
        )

    cluster = MackayIcosahedron(
        order=n,
        coordinates=coordinates,
        shell_index=shell_index,
        edges=edges,
        shell_counts=counts,
        metadata={
            "geometry": "concentric ideal Mackay-style icosahedral shells",
            "shell_formula": "10*s^2 + 2",
            "total_formula": "(10*n^3 + 15*n^2 + 11*n + 3)/3",
            "nearest_neighbor_facet_spacing": 1.0,
            "inter_shell_neighbor_cutoff": 1.0,
            "central_site_included": True,
            "relaxed_geometry": False,
            "face_count": 20,
            "flux_axis": "fivefold icosahedral vertex axis aligned with laboratory z",
        },
    )
    if cluster.connected_component_count != 1:
        raise AssertionError("Mackay cluster neighbor graph is not connected")
    if not bool(np.all(np.isfinite(cluster.coordinates))):
        raise FloatingPointError("Mackay cluster coordinates contain NaN or infinity")
    if not bool(np.all(np.isfinite(cluster.edge_lengths))):
        raise FloatingPointError("Mackay cluster bond lengths contain NaN or infinity")
    return cluster


def build_peierls_hamiltonian(
    cluster: MackayIcosahedron,
    *,
    hopping: float = 1.0,
    flux_density: float = 0.0,
    onsite_energy: float | NDArray[np.float64] = 0.0,
) -> sparse.csr_matrix:
    """Build a spinless nearest-neighbor cluster Hamiltonian with orbital flux.

    In the symmetric gauge A = B(-y,x,0)/2, the straight-bond Peierls phase
    from site i to j is B(x_i*y_j-y_i*x_j)/2.  The real hopping is multiplied
    by exp(i phase), and the reverse bond is its Hermitian conjugate.

    ``flux_density`` is a TRS-breaking orbital Peierls field.  It is not the
    honeycomb Haldane mass and must not be interpreted as a validated Chern term.
    """
    hopping_value = float(hopping)
    field_value = float(flux_density)
    if not math.isfinite(hopping_value) or hopping_value == 0.0:
        raise ValueError("hopping must be finite and nonzero")
    if not math.isfinite(field_value):
        raise ValueError("flux_density must be finite")

    if np.isscalar(onsite_energy):
        # A scalar onsite energy is repeated identically on every atomic site.
        onsite = np.full(cluster.n_sites, float(onsite_energy), dtype=_FLOAT)
    else:
        # A site-resolved onsite profile must contain one finite energy per atom.
        onsite = np.asarray(onsite_energy, dtype=_FLOAT)
        if onsite.shape != (cluster.n_sites,):
            raise ValueError("onsite_energy array must have one value per cluster site")
        onsite = np.array(onsite, dtype=_FLOAT, copy=True)
    if not bool(np.all(np.isfinite(onsite))):
        raise ValueError("onsite_energy must contain only finite values")

    # Every stored edge is directed from its smaller global index to its larger index.
    first = cluster.edges[:, 0]
    second = cluster.edges[:, 1]
    first_positions = cluster.coordinates[first]
    second_positions = cluster.coordinates[second]

    # The symmetric-gauge line integral gives the orbital phase accumulated along each straight bond.
    peierls_phase = 0.5 * field_value * (
        first_positions[:, 0] * second_positions[:, 1]
        - first_positions[:, 1] * second_positions[:, 0]
    )
    # The directed hopping acquires a unit-modulus Peierls phase under the chosen charge convention.
    directed_hopping = -hopping_value * np.exp(1.0j * peierls_phase)

    # Both bond orientations are inserted so the sparse Hamiltonian is explicitly Hermitian.
    rows = np.concatenate((first, second, np.arange(cluster.n_sites, dtype=_INT)))
    columns = np.concatenate((second, first, np.arange(cluster.n_sites, dtype=_INT)))
    values = np.concatenate((directed_hopping, np.conjugate(directed_hopping), onsite.astype(_COMPLEX)))
    hamiltonian = sparse.coo_matrix(
        (values, (rows, columns)),
        shape=(cluster.n_sites, cluster.n_sites),
        dtype=_COMPLEX,
    ).tocsr()
    hamiltonian.sum_duplicates()

    # Hermiticity is required for a real energy spectrum and unitary quantum dynamics.
    hermiticity_error = sparse.linalg.norm(hamiltonian - hamiltonian.getH())
    if not math.isfinite(float(hermiticity_error)) or hermiticity_error > 1.0e-13:
        raise AssertionError(f"cluster Hamiltonian is not Hermitian: {hermiticity_error:.17g}")
    return hamiltonian


def time_reversal_conjugation_residual(
    hamiltonian_positive_field: sparse.spmatrix,
    hamiltonian_negative_field: sparse.spmatrix,
) -> float:
    """Measure spinless TR covariance H(-B) = H(B)* for a pair of fields."""
    if hamiltonian_positive_field.shape != hamiltonian_negative_field.shape:
        raise ValueError("Hamiltonians must have matching dimensions")
    # Spinless time reversal is complex conjugation and reverses the orbital magnetic field.
    residual = hamiltonian_negative_field - hamiltonian_positive_field.conjugate()
    return float(sparse.linalg.norm(residual))


def time_reversal_breaking_residual(hamiltonian: sparse.spmatrix) -> float:
    """Measure departure from spinless time-reversal invariance at fixed field."""
    # A spinless Hamiltonian is time-reversal invariant when it can be made real in this fixed site gauge.
    return float(sparse.linalg.norm(hamiltonian - hamiltonian.conjugate()))
