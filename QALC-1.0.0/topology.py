"""QALC Stage 4: real-space topological diagnostics and benchmark models.

Units: hbar = 1, energies are in eV, and lengths are in lattice units.
No implicit unit conversions are performed.

This module implements:
  * the Bott index on a periodic finite torus;
  * the Bianco--Resta local Chern marker for finite open samples;
  * the Baue--Marrazzo periodic local Chern marker for periodic supercells;
  * the two-dimensional class-A spectral localizer;
  * QWZ and Haldane validation Hamiltonians and a trivial reference.

The sign conventions in the formulas are kept explicit.  The original QALC
Stage 4 draft paired the published Bianco--Resta marker with Bott and localizer
orientations of the opposite sign.  This implementation uses the inverse Bott
commutator order and the opposite localizer Y-Clifford orientation, with the
same positive half-signature rule, so all diagnostics report the same oriented
Chern number.  The required convention amendment is documented separately.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from itertools import product
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg, sparse
from scipy.sparse import csr_matrix


_COMPLEX = np.complex128
_FLOAT = np.float64


@dataclass(frozen=True)
class LatticeModel:
    """A periodic and open real-space representation of one periodic bulk model."""

    name: str
    nx: int
    ny: int
    hamiltonian_periodic: csr_matrix
    hamiltonian_open: csr_matrix
    coordinates: NDArray[np.float64]
    cell_coordinates: NDArray[np.float64]
    lattice_vectors: NDArray[np.float64]
    orbital_offsets: NDArray[np.float64]
    fermi_energy: float = 0.0
    metadata: dict[str, Any] | None = None

    @property
    def n_basis(self) -> int:
        return int(self.coordinates.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.nx * self.ny)

    @property
    def n_orbitals(self) -> int:
        return int(self.orbital_offsets.shape[0])

    @property
    def unit_cell_area(self) -> float:
        # The absolute determinant is the physical area spanned by the two lattice vectors.
        return float(abs(np.linalg.det(self.lattice_vectors)))

    @property
    def fractional_coordinates(self) -> NDArray[np.float64]:
        # Express physical orbital positions in the primitive lattice basis for torus phases.
        return np.asarray(self.coordinates @ np.linalg.inv(self.lattice_vectors).T, dtype=_FLOAT)


@dataclass(frozen=True)
class OccupiedSubspace:
    """Occupied eigenspace and energy-gap information at a chosen Fermi level."""

    energies: NDArray[np.float64]
    vectors: NDArray[np.complex128]
    occupied_count: int
    gap_below: float
    gap_above: float
    spectral_gap: float

    @property
    def projector(self) -> NDArray[np.complex128]:
        # The occupied-state projector is formed from an orthonormal occupied basis.
        return self.vectors @ self.vectors.conj().T


@dataclass(frozen=True)
class BottResult:
    index: int | None
    raw_value: float | None
    defined: bool
    reason: str | None
    occupied_gap: float
    min_projected_singular_value_x: float | None
    min_projected_singular_value_y: float | None
    branch_cut_distance: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LocalChernMarkerResult:
    marker: NDArray[np.float64]
    occupied_gap: float
    total_marker: float
    normalization_area: float
    boundary_condition: str
    formula: str

    def to_dict(self, *, include_marker: bool = True) -> dict[str, Any]:
        values = asdict(self)
        if not include_marker:
            values.pop("marker", None)
        else:
            values["marker"] = self.marker.tolist()
        return values


@dataclass(frozen=True)
class PeriodicLocalChernMarkerResult:
    marker: NDArray[np.float64]
    integrated_marker: float
    occupied_gap: float
    min_overlap_singular_value: float
    method: str

    def to_dict(self, *, include_marker: bool = True) -> dict[str, Any]:
        values = asdict(self)
        if not include_marker:
            values.pop("marker", None)
        else:
            values["marker"] = self.marker.tolist()
        return values


@dataclass(frozen=True)
class LocalizerResult:
    index: int | None
    defined: bool
    reason: str | None
    kappa: float
    localizer_gap: float
    signature: int | None
    min_eigenvalue: float | None
    max_eigenvalue: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LocalizerScanResult:
    records: tuple[LocalizerResult, ...]
    stable_index: int | None
    stable: bool
    reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "records": [record.to_dict() for record in self.records],
            "stable_index": self.stable_index,
            "stable": self.stable,
            "reason": self.reason,
        }


def _as_hermitian_dense(hamiltonian: ArrayLike | sparse.spmatrix,
                        *, tolerance: float = 1.0e-12) -> NDArray[np.complex128]:
    """Validate and return a finite square Hermitian matrix as complex128."""
    matrix = np.asarray(hamiltonian.toarray() if sparse.issparse(hamiltonian) else hamiltonian,
                        dtype=_COMPLEX)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Hamiltonian must be a non-empty square matrix")
    if not bool(np.all(np.isfinite(matrix))):
        raise ValueError("Hamiltonian contains NaN or infinity")
    # Hermiticity is the self-adjointness condition required by all three diagnostics.
    error = float(np.linalg.norm(matrix - matrix.conj().T, ord="fro"))
    if error > tolerance:
        raise ValueError(f"Hamiltonian is not Hermitian: Frobenius error={error:.17g}")
    return matrix


def _as_coordinates(coordinates: ArrayLike, n_basis: int) -> NDArray[np.float64]:
    """Validate real Cartesian coordinates, one row per basis orbital."""
    values = np.asarray(coordinates, dtype=_FLOAT)
    if values.shape != (n_basis, 2):
        raise ValueError("coordinates must have shape (Hamiltonian dimension, 2)")
    if not bool(np.all(np.isfinite(values))):
        raise ValueError("coordinates must be finite")
    return np.array(values, dtype=_FLOAT, copy=True)


def occupied_subspace(
    hamiltonian: ArrayLike | sparse.spmatrix,
    fermi_energy: float = 0.0,
    *,
    gap_tolerance: float = 1.0e-10,
) -> OccupiedSubspace:
    """Diagonalize H and require a resolved Fermi gap before constructing P."""
    matrix = _as_hermitian_dense(hamiltonian)
    ef = float(fermi_energy)
    if not math.isfinite(ef):
        raise ValueError("fermi_energy must be finite")
    if not math.isfinite(gap_tolerance) or gap_tolerance < 0.0:
        raise ValueError("gap_tolerance must be finite and non-negative")

    # Hermitian diagonalization returns real energies and an orthonormal eigenbasis.
    energies, eigenvectors = linalg.eigh(matrix, check_finite=True, driver="evd")
    occupied_mask = energies < ef
    occupied_count = int(np.count_nonzero(occupied_mask))
    if occupied_count == 0 or occupied_count == energies.size:
        raise ValueError("Fermi energy does not separate occupied and unoccupied states")

    # The nearest occupied and unoccupied eigenvalues determine the insulating gap.
    gap_below = float(ef - energies[occupied_count - 1])
    gap_above = float(energies[occupied_count] - ef)
    spectral_gap = float(energies[occupied_count] - energies[occupied_count - 1])
    if min(gap_below, gap_above, spectral_gap) <= gap_tolerance:
        raise ValueError(
            "Fermi level is not separated from the spectrum by the requested gap tolerance"
        )
    return OccupiedSubspace(
        energies=np.asarray(energies, dtype=_FLOAT),
        vectors=np.asarray(eigenvectors[:, occupied_mask], dtype=_COMPLEX),
        occupied_count=occupied_count,
        gap_below=gap_below,
        gap_above=gap_above,
        spectral_gap=spectral_gap,
    )


def bott_index(
    hamiltonian: ArrayLike | sparse.spmatrix,
    fractional_coordinates: ArrayLike,
    nx: int,
    ny: int,
    fermi_energy: float = 0.0,
    *,
    singular_value_tolerance: float = 1.0e-8,
    branch_cut_tolerance: float = 1.0e-8,
    integer_tolerance: float = 1.0e-6,
) -> BottResult:
    """Compute the QALC Bott index with periodic position operators.

    The oriented product is U_Y U_X U_Y^dagger U_X^dagger, with
    U_X=P exp(i 2 pi X/L_x) P+(I-P), and similarly for Y.  The compressed
    occupied-space operators are polar-unitarized after a singular-value check,
    as required for a stable Bott commutator.  This product order is the inverse
    orientation of U_X U_Y U_X^dagger U_Y^dagger and is selected to match the
    published Bianco--Resta marker convention.  Coordinates are fractional
    primitive-lattice coordinates of every physical orbital, including
    within-cell sublattice offsets.

    This construction assumes periodic position operators and is unreliable for
    OPEN finite clusters.  It is a torus invariant, not an open-flake marker.
    """
    if isinstance(nx, bool) or isinstance(ny, bool) or int(nx) < 2 or int(ny) < 2:
        raise ValueError("nx and ny must be integers greater than or equal to two")
    matrix = _as_hermitian_dense(hamiltonian)
    fractional = _as_coordinates(fractional_coordinates, matrix.shape[0])
    for value, name in ((singular_value_tolerance, "singular_value_tolerance"),
                        (branch_cut_tolerance, "branch_cut_tolerance"),
                        (integer_tolerance, "integer_tolerance")):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and strictly positive")

    # The Fermi gap is checked before any projected position matrices are trusted.
    occupied = occupied_subspace(matrix, fermi_energy)
    vectors = occupied.vectors

    # Exponentials of the periodic cell coordinates are single-valued on the torus.
    phase_x = np.exp(2.0j * np.pi * fractional[:, 0] / float(nx))
    phase_y = np.exp(2.0j * np.pi * fractional[:, 1] / float(ny))

    # These are the occupied-space compressions of P exp(i 2 pi X/L) P and its Y analogue.
    projected_x = vectors.conj().T @ (phase_x[:, None] * vectors)
    projected_y = vectors.conj().T @ (phase_y[:, None] * vectors)
    singular_x = linalg.svdvals(projected_x, check_finite=True)
    singular_y = linalg.svdvals(projected_y, check_finite=True)
    min_sx = float(np.min(singular_x))
    min_sy = float(np.min(singular_y))
    if min_sx <= singular_value_tolerance or min_sy <= singular_value_tolerance:
        return BottResult(None, None, False,
                          "projected periodic position operator is singular",
                          occupied.spectral_gap, min_sx, min_sy, None)

    # Polar factors convert the compressed coordinate operators into genuine occupied-space unitaries.
    left_x, _, right_x = linalg.svd(projected_x, full_matrices=False, check_finite=True)
    left_y, _, right_y = linalg.svd(projected_y, full_matrices=False, check_finite=True)
    unitary_x = left_x @ right_x
    unitary_y = left_y @ right_y
    # This reversed commutator orientation matches the published local-marker sign convention.
    commutator_product = (
        unitary_y @ unitary_x @ unitary_y.conj().T @ unitary_x.conj().T
    )
    # The principal eigenvalue arguments are the imaginary parts of the matrix logarithm.
    eigenvalues = linalg.eigvals(commutator_product, check_finite=True)
    if not bool(np.all(np.isfinite(eigenvalues))):
        return BottResult(None, None, False, "non-finite Bott commutator spectrum",
                          occupied.spectral_gap, min_sx, min_sy, None)

    # The branch cut of the principal complex logarithm lies on the negative real axis.
    angles = np.angle(eigenvalues)
    branch_distance = float(np.min(np.pi - np.abs(angles)))
    if branch_distance <= branch_cut_tolerance:
        return BottResult(None, None, False,
                          "Bott commutator spectrum approaches the principal-log branch cut",
                          occupied.spectral_gap, min_sx, min_sy, branch_distance)

    # The trace of the principal logarithm is the sum of its eigenvalue logarithms.
    raw_index = float(np.sum(angles, dtype=np.float64) / (2.0 * np.pi))
    nearest_integer = int(np.rint(raw_index))
    if abs(raw_index - nearest_integer) > integer_tolerance:
        return BottResult(None, raw_index, False,
                          "Bott trace is not numerically close to an integer",
                          occupied.spectral_gap, min_sx, min_sy, branch_distance)
    return BottResult(nearest_integer, raw_index, True, None,
                      occupied.spectral_gap, min_sx, min_sy, branch_distance)


def bianco_resta_local_chern_marker(
    hamiltonian: ArrayLike | sparse.spmatrix,
    coordinates: ArrayLike,
    fermi_energy: float = 0.0,
    *,
    unit_cell_area: float = 1.0,
) -> LocalChernMarkerResult:
    """Compute the published Bianco--Resta marker for a finite open sample.

    Formula: C(r) = -(4 pi / A_cell) Im <r| P X (I-P) Y P |r>.
    The operator order and negative prefactor are kept exactly.  The result is
    site/orbital-resolved; the sum over a bulk unit cell gives the bulk Chern
    number.  On a finite open flake, the total marker over all orbitals vanishes.

    Do not use Cartesian sawtooth coordinates to call this a periodic-torus
    formula.  Use ``periodic_local_chern_marker`` for PBCs.
    """
    matrix = _as_hermitian_dense(hamiltonian)
    positions = _as_coordinates(coordinates, matrix.shape[0])
    area = float(unit_cell_area)
    if not math.isfinite(area) or area <= 0.0:
        raise ValueError("unit_cell_area must be finite and strictly positive")

    # The Fermi projector is built only after verifying a nonzero occupied/unoccupied gap.
    occupied = occupied_subspace(matrix, fermi_energy)
    projector = occupied.projector
    complement = np.eye(matrix.shape[0], dtype=_COMPLEX) - projector

    # Cartesian position operators are diagonal in the localized orbital basis.
    x_operator = np.diag(positions[:, 0])
    y_operator = np.diag(positions[:, 1])

    # This matrix product is precisely P X (I-P) Y P in the Bianco--Resta expression.
    marker_operator = projector @ x_operator @ complement @ y_operator @ projector
    # The published negative 4 pi prefactor maps the imaginary diagonal to the marker.
    marker = (-4.0 * np.pi / area) * np.imag(np.diag(marker_operator))
    if not bool(np.all(np.isfinite(marker))):
        raise FloatingPointError("Bianco--Resta marker contains NaN or infinity")
    return LocalChernMarkerResult(
        marker=np.asarray(marker, dtype=_FLOAT),
        occupied_gap=occupied.spectral_gap,
        total_marker=float(np.sum(marker, dtype=np.float64)),
        normalization_area=area,
        boundary_condition="open finite sample",
        formula="-(4*pi/unit_cell_area)*Im diag(P X (I-P) Y P)",
    )


def bulk_average_marker(
    marker: ArrayLike,
    cell_coordinates: ArrayLike,
    nx: int,
    ny: int,
    *,
    trim_cells: int = 2,
) -> float:
    """Average the sum of orbital markers per retained bulk unit cell."""
    values = np.asarray(marker, dtype=_FLOAT)
    cells = np.asarray(cell_coordinates, dtype=_FLOAT)
    if values.ndim != 1 or cells.shape != (values.size, 2):
        raise ValueError("marker and cell_coordinates dimensions do not match")
    if isinstance(trim_cells, bool) or not isinstance(trim_cells, (int, np.integer)):
        raise ValueError("trim_cells must be an integer")
    trim = int(trim_cells)
    if trim < 0 or 2 * trim >= min(nx, ny):
        raise ValueError("trim_cells removes the entire sample")

    # Retain only complete unit cells separated from the open edges by trim_cells.
    cell_mask = (
        (cells[:, 0] >= trim) & (cells[:, 0] < nx - trim)
        & (cells[:, 1] >= trim) & (cells[:, 1] < ny - trim)
    )
    retained_cells = (nx - 2 * trim) * (ny - 2 * trim)
    # Summing orbital markers and dividing by cell count gives the bulk invariant.
    return float(np.sum(values[cell_mask], dtype=np.float64) / retained_cells)


def periodic_local_chern_marker(
    hamiltonian: ArrayLike | sparse.spmatrix,
    coordinates: ArrayLike,
    nx: int,
    ny: int,
    lattice_vectors: ArrayLike,
    fermi_energy: float = 0.0,
    *,
    overlap_tolerance: float = 1.0e-8,
) -> PeriodicLocalChernMarkerResult:
    """Compute Baue--Marrazzo's periodic-supercell local Chern marker.

    This is the PBC counterpart needed because the ordinary Cartesian position
    operator is ill-defined on a torus.  It follows Eqs. (4), (7), and (9) of
    Baue and Marrazzo, Phys. Rev. B 109, 014206 (2024), arXiv:2310.15783.

    The reciprocal supercell vectors are used to transport the Gamma occupied
    frame to the supercell Brillouin-zone boundary.  Its integrated marker is
    the sum over all localized orbital states in the supercell.
    """
    if isinstance(nx, bool) or isinstance(ny, bool) or int(nx) < 2 or int(ny) < 2:
        raise ValueError("nx and ny must be integers greater than or equal to two")
    matrix = _as_hermitian_dense(hamiltonian)
    positions = _as_coordinates(coordinates, matrix.shape[0])
    lattice = np.asarray(lattice_vectors, dtype=_FLOAT)
    if lattice.shape != (2, 2) or not bool(np.all(np.isfinite(lattice))):
        raise ValueError("lattice_vectors must be a finite 2x2 matrix with vectors in columns")
    if abs(float(np.linalg.det(lattice))) <= np.finfo(_FLOAT).eps:
        raise ValueError("lattice_vectors must span a nonzero area")
    if not math.isfinite(overlap_tolerance) or overlap_tolerance <= 0.0:
        raise ValueError("overlap_tolerance must be finite and strictly positive")

    # The occupied Gamma-point frame is the projector anchor in the periodic construction.
    occupied = occupied_subspace(matrix, fermi_energy)
    gamma_vectors = occupied.vectors

    # Reciprocal primitive vectors satisfy a_i dot b_j = 2 pi delta_ij.
    reciprocal_vectors = 2.0 * np.pi * np.linalg.inv(lattice.T)
    # Dividing by the supercell repetition counts gives its reciprocal generators.
    supercell_b1 = reciprocal_vectors[:, 0] / float(nx)
    supercell_b2 = reciprocal_vectors[:, 1] / float(ny)

    translated_projectors: list[NDArray[np.complex128]] = []
    minimum_overlap = math.inf
    for reciprocal_vector in (supercell_b1, supercell_b2):
        # Multiplication by the phase transports every orbital by the reciprocal vector.
        phase = np.exp(-1.0j * (positions @ reciprocal_vector))
        translated_frame = phase[:, None] * gamma_vectors
        # This overlap matrix is the gauge-covariant frame correction in the published formula.
        overlap = gamma_vectors.conj().T @ translated_frame
        singular_values = linalg.svdvals(overlap, check_finite=True)
        smallest = float(np.min(singular_values))
        minimum_overlap = min(minimum_overlap, smallest)
        if smallest <= overlap_tolerance:
            raise ValueError(
                "periodic local Chern marker is undefined: reciprocal overlap is singular"
            )
        # Right multiplication by overlap^{-1} produces the dual transported frame.
        dual_frame = linalg.solve(overlap.T, translated_frame.T, assume_a="gen").T
        # Each transported projector is the projector onto the corresponding dual frame.
        translated_projectors.append(dual_frame @ dual_frame.conj().T)

    # Noncommutation of the two transported projectors carries the periodic Chern marker.
    commutator = (
        translated_projectors[0] @ translated_projectors[1]
        - translated_projectors[1] @ translated_projectors[0]
    )
    # The Gamma projector closes the local marker expression in the occupied subspace.
    marker_operator = commutator @ (gamma_vectors @ gamma_vectors.conj().T)
    # The -1/(2 pi) imaginary diagonal is the periodic marker of Baue and Marrazzo.
    marker = -(1.0 / (2.0 * np.pi)) * np.imag(np.diag(marker_operator))
    if not bool(np.all(np.isfinite(marker))):
        raise FloatingPointError("periodic local Chern marker contains NaN or infinity")
    return PeriodicLocalChernMarkerResult(
        marker=np.asarray(marker, dtype=_FLOAT),
        integrated_marker=float(np.sum(marker, dtype=np.float64)),
        occupied_gap=occupied.spectral_gap,
        min_overlap_singular_value=minimum_overlap,
        method="Baue-Marrazzo periodic-supercell marker (PRB 109, 014206, 2024)",
    )


def spectral_localizer(
    hamiltonian: ArrayLike | sparse.spmatrix,
    coordinates: ArrayLike,
    point: Sequence[float],
    fermi_energy: float,
    kappa: float,
    *,
    gap_tolerance: float = 1.0e-9,
) -> LocalizerResult:
    """Compute the 2D class-A spectral-localizer half-signature at one point.

    L_k = [[H-E I, kappa((X-xI)+i(Y-yI))],
           [kappa((X-xI)-i(Y-yI)), -(H-E I)]].
    This Y-orientation is chosen so the half-signature agrees with the
    Bianco--Resta convention C(r)=-4 pi Im <r|P X (I-P) Y P|r>.
    The reported index is signature(L_k)/2 and is UNDEFINED unless the
    smallest absolute localizer eigenvalue exceeds ``gap_tolerance``.
    """
    matrix = _as_hermitian_dense(hamiltonian)
    positions = _as_coordinates(coordinates, matrix.shape[0])
    target = np.asarray(point, dtype=_FLOAT)
    if target.shape != (2,) or not bool(np.all(np.isfinite(target))):
        raise ValueError("point must contain two finite Cartesian coordinates")
    energy = float(fermi_energy)
    strength = float(kappa)
    if not math.isfinite(energy):
        raise ValueError("fermi_energy must be finite")
    if not math.isfinite(strength) or strength <= 0.0:
        raise ValueError("kappa must be finite and strictly positive")
    if not math.isfinite(gap_tolerance) or gap_tolerance < 0.0:
        raise ValueError("gap_tolerance must be finite and non-negative")

    # The shifted Hamiltonian measures energy relative to the selected Fermi level.
    shifted_hamiltonian = matrix - energy * np.eye(matrix.shape[0], dtype=_COMPLEX)
    # Position offsets are measured relative to the spatial point where topology is probed.
    shifted_x = np.diag(positions[:, 0] - target[0])
    shifted_y = np.diag(positions[:, 1] - target[1])
    # The top-right block uses X+iY so the index orientation matches the local Chern marker.
    upper_right = strength * (shifted_x + 1.0j * shifted_y)
    # The bottom-left block is its adjoint, which makes the localizer Hermitian.
    lower_left = upper_right.conj().T
    # The lower-right Hamiltonian block has the opposite sign in the class-A localizer.
    lower_right = -shifted_hamiltonian
    localizer = np.block([
        [shifted_hamiltonian, upper_right],
        [lower_left, lower_right],
    ])

    # A Hermitian eigensolver gives the signed spectrum needed for the signature.
    eigenvalues = linalg.eigvalsh(localizer, check_finite=True, driver="evd")
    if not bool(np.all(np.isfinite(eigenvalues))):
        return LocalizerResult(None, False, "non-finite localizer spectrum", strength,
                               0.0, None, None, None)
    localizer_gap = float(np.min(np.abs(eigenvalues)))
    if localizer_gap <= gap_tolerance:
        return LocalizerResult(None, False, "localizer is not spectrally gapped",
                               strength, localizer_gap, None,
                               float(eigenvalues[0]), float(eigenvalues[-1]))

    # The signature is the number of positive eigenvalues minus the number of negatives.
    signature = int(np.count_nonzero(eigenvalues > 0.0)
                    - np.count_nonzero(eigenvalues < 0.0))
    if signature % 2 != 0:
        return LocalizerResult(None, False, "localizer signature is odd; half-signature is not integral",
                               strength, localizer_gap, signature,
                               float(eigenvalues[0]), float(eigenvalues[-1]))
    # The class-A local Chern index is exactly half of the localizer signature.
    index = signature // 2
    return LocalizerResult(index, True, None, strength, localizer_gap, signature,
                           float(eigenvalues[0]), float(eigenvalues[-1]))


def scan_localizer_kappa(
    hamiltonian: ArrayLike | sparse.spmatrix,
    coordinates: ArrayLike,
    point: Sequence[float],
    fermi_energy: float,
    kappas: Iterable[float],
    *,
    gap_tolerance: float = 1.0e-9,
) -> LocalizerScanResult:
    """Scan kappa and require all defined, gapped indices to agree."""
    values = tuple(float(value) for value in kappas)
    if not values or any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("kappas must be a non-empty sequence of finite positive values")
    records = tuple(
        spectral_localizer(hamiltonian, coordinates, point, fermi_energy,
                           value, gap_tolerance=gap_tolerance)
        for value in values
    )
    defined_indices = [record.index for record in records if record.defined]
    if not defined_indices:
        return LocalizerScanResult(records, None, False,
                                   "no scanned kappa produced a gapped localizer")
    if len(set(defined_indices)) != 1:
        return LocalizerScanResult(records, None, False,
                                   "gapped localizer index changes across the kappa scan")
    stable_index = int(defined_indices[0])
    return LocalizerScanResult(records, stable_index, True, None)


def qwz_bloch_hamiltonian(kx: float, ky: float, mass: float) -> NDArray[np.complex128]:
    """QWZ Bloch Hamiltonian H=sin(kx)sx+sin(ky)sy+(u+cos(kx)+cos(ky))sz."""
    kx_value, ky_value, u = float(kx), float(ky), float(mass)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=_COMPLEX)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=_COMPLEX)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=_COMPLEX)
    # The three Pauli components reproduce the Hamiltonian specified in the QALC contract.
    return (math.sin(kx_value) * sx + math.sin(ky_value) * sy
            + (u + math.cos(kx_value) + math.cos(ky_value)) * sz)


def qwz_analytic_chern(mass: float) -> int:
    """Return the lower-band QWZ Chern number in the A=i<u|grad_k u> convention.

    The four massive Dirac points at the time-reversal-invariant momenta have
    alternating orientation; summing their half-integer contributions gives
    C = (sgn(u+2)-2 sgn(u)+sgn(u-2))/2.
    """
    value = float(mass)
    if not math.isfinite(value):
        raise ValueError("QWZ mass must be finite")
    if value in (-2.0, 0.0, 2.0):
        raise ValueError("QWZ Chern number is undefined at a gap-closing mass")
    return int(round(0.5 * (np.sign(value + 2.0) - 2.0 * np.sign(value) + np.sign(value - 2.0))))


def haldane_bloch_hamiltonian(
    k1: float,
    k2: float,
    *,
    t1: float = 1.0,
    t2: float = 0.15,
    phi: float = np.pi / 2.0,
    mass: float = 0.0,
) -> NDArray[np.complex128]:
    """Two-band Haldane model in a two-vector honeycomb Bravais basis.

    The valley masses close at |M|=3 sqrt(3) |t2 sin(phi)|.  The Bloch basis
    has off-diagonal nearest-neighbor amplitude -t1(1+exp(ik1)+exp(ik2)).
    """
    parameters = (k1, k2, t1, t2, phi, mass)
    if not all(math.isfinite(float(value)) for value in parameters):
        raise ValueError("Haldane parameters and momenta must be finite")
    # Three nearest-neighbor bonds form the off-diagonal honeycomb Bloch element.
    off_diagonal = -t1 * (1.0 + np.exp(1.0j * k1) + np.exp(1.0j * k2))
    # The imaginary next-nearest-neighbor hopping generates opposite valley masses.
    mass_term = mass - 2.0 * t2 * math.sin(phi) * (
        math.sin(k1) - math.sin(k2) + math.sin(k2 - k1)
    )
    # The real next-nearest-neighbor hopping shifts both bands without changing eigenvectors.
    scalar_term = 2.0 * t2 * math.cos(phi) * (
        math.cos(k1) + math.cos(k2) + math.cos(k2 - k1)
    )
    return np.array([
        [scalar_term + mass_term, off_diagonal],
        [np.conjugate(off_diagonal), scalar_term - mass_term],
    ], dtype=_COMPLEX)


def bloch_chern_fhs(
    bloch_hamiltonian: Callable[[float, float], ArrayLike],
    mesh_size: int = 41,
) -> tuple[int, float, float]:
    """Calculate the occupied-band Chern integer with the Fukui-Hatsugai-Suzuki mesh.

    The sign convention uses the clockwise plaquette product
    U_y(k) U_x(k+y) U_y(k+x)^* U_x(k)^*, summed with +Arg/(2 pi).
    With A_mu=i<u|partial_mu u>, this orientation integrates the usual Berry
    curvature and is the reciprocal-space sign paired with the local marker.
    This is retained as an independent cross-check, not as
    a replacement for the required real-space diagnostics.
    """
    if isinstance(mesh_size, bool) or int(mesh_size) < 5:
        raise ValueError("mesh_size must be an integer of at least five")
    size = int(mesh_size)
    momenta = 2.0 * np.pi * np.arange(size, dtype=_FLOAT) / float(size)
    occupied_vectors = np.empty((size, size, 2), dtype=_COMPLEX)
    minimum_gap = math.inf
    for ix, kx in enumerate(momenta):
        for iy, ky in enumerate(momenta):
            # The lower eigenvector is the single occupied band in each benchmark model.
            energies, vectors = linalg.eigh(np.asarray(bloch_hamiltonian(kx, ky), dtype=_COMPLEX))
            if energies.size != 2:
                raise ValueError("FHS reference currently requires a two-band Bloch Hamiltonian")
            minimum_gap = min(minimum_gap, float(energies[1] - energies[0]))
            occupied_vectors[ix, iy] = vectors[:, 0]
    if minimum_gap <= 1.0e-10:
        raise ValueError("Bloch model closes its gap on the FHS momentum mesh")

    # Neighbor overlaps define gauge-invariant link phases for the occupied band.
    link_x = np.empty((size, size), dtype=_COMPLEX)
    link_y = np.empty((size, size), dtype=_COMPLEX)
    for ix in range(size):
        for iy in range(size):
            overlap_x = np.vdot(occupied_vectors[ix, iy], occupied_vectors[(ix + 1) % size, iy])
            overlap_y = np.vdot(occupied_vectors[ix, iy], occupied_vectors[ix, (iy + 1) % size])
            if abs(overlap_x) == 0.0 or abs(overlap_y) == 0.0:
                raise ValueError("FHS link overlap vanished on the selected mesh")
            link_x[ix, iy] = overlap_x / abs(overlap_x)
            link_y[ix, iy] = overlap_y / abs(overlap_y)

    # The oriented plaquette phase is the product of links around each reciprocal cell.
    curvature_sum = 0.0
    for ix in range(size):
        for iy in range(size):
            plaquette = (
                link_y[ix, iy]
                * link_x[ix, (iy + 1) % size]
                * np.conjugate(link_y[(ix + 1) % size, iy])
                * np.conjugate(link_x[ix, iy])
            )
            curvature_sum += float(np.angle(plaquette))
    raw_chern = curvature_sum / (2.0 * np.pi)
    nearest_integer = int(np.rint(raw_chern))
    if abs(raw_chern - nearest_integer) > 1.0e-6:
        raise FloatingPointError("FHS mesh sum did not converge to an integer")
    return nearest_integer, float(minimum_gap), float(raw_chern)


def direct_band_gap_at_points(
    bloch_hamiltonian: Callable[[float, float], ArrayLike],
    momenta: Sequence[tuple[float, float]],
) -> float:
    """Return the smallest direct two-band gap on a supplied momentum set."""
    if not momenta:
        raise ValueError("momenta must be a non-empty sequence")
    # The direct gap is the upper-band energy minus the lower-band energy at each point.
    gaps = []
    for kx, ky in momenta:
        energies = linalg.eigvalsh(np.asarray(bloch_hamiltonian(kx, ky), dtype=_COMPLEX))
        if energies.size != 2:
            raise ValueError("direct_band_gap_at_points requires a two-band Hamiltonian")
        gaps.append(float(energies[1] - energies[0]))
    return float(min(gaps))


def _bloch_fourier_model(
    name: str,
    nx: int,
    ny: int,
    bloch_hamiltonian: Callable[[float, float], ArrayLike],
    displacement_set: Sequence[tuple[int, int]],
    lattice_vectors: ArrayLike,
    orbital_offsets: ArrayLike,
    *,
    metadata: dict[str, Any] | None = None,
) -> LatticeModel:
    """Fourier transform a finite-range two-band Bloch model to periodic/open samples."""
    if isinstance(nx, bool) or isinstance(ny, bool) or int(nx) < 4 or int(ny) < 4:
        raise ValueError("nx and ny must be integers of at least four")
    nx, ny = int(nx), int(ny)
    lattice = np.asarray(lattice_vectors, dtype=_FLOAT)
    offsets = np.asarray(orbital_offsets, dtype=_FLOAT)
    if lattice.shape != (2, 2) or offsets.shape != (2, 2):
        raise ValueError("this benchmark builder requires 2D lattice vectors and two orbital offsets")
    if abs(float(np.linalg.det(lattice))) <= np.finfo(_FLOAT).eps:
        raise ValueError("lattice vectors must span a nonzero area")

    # The discrete momentum mesh samples one reciprocal supercell uniformly.
    momenta_x = 2.0 * np.pi * np.arange(nx, dtype=_FLOAT) / float(nx)
    momenta_y = 2.0 * np.pi * np.arange(ny, dtype=_FLOAT) / float(ny)
    hopping_blocks: dict[tuple[int, int], NDArray[np.complex128]] = {}
    for dx, dy in displacement_set:
        # Fourier inversion isolates the real-space hopping associated with one cell displacement.
        block = np.zeros((2, 2), dtype=_COMPLEX)
        for kx in momenta_x:
            for ky in momenta_y:
                block += np.asarray(bloch_hamiltonian(float(kx), float(ky)), dtype=_COMPLEX) * np.exp(
                    -1.0j * (kx * dx + ky * dy)
                )
        block /= float(nx * ny)
        if not bool(np.all(np.isfinite(block))):
            raise FloatingPointError("Fourier hopping block contains a non-finite value")
        hopping_blocks[(int(dx), int(dy))] = block

    def assemble(periodic: bool) -> csr_matrix:
        # Every cell-orbital pair is assigned one unique basis index.
        dimension = 2 * nx * ny
        rows: list[int] = []
        columns: list[int] = []
        values: list[complex] = []

        def basis_index(x: int, y: int, orbital: int) -> int | None:
            if periodic:
                x %= nx
                y %= ny
            elif not (0 <= x < nx and 0 <= y < ny):
                return None
            return 2 * (x * ny + y) + orbital

        # Fourier coefficients are added as directed matrix blocks; Hermiticity is checked below.
        for x in range(nx):
            for y in range(ny):
                for (dx, dy), block in hopping_blocks.items():
                    for orbital_a in range(2):
                        for orbital_b in range(2):
                            row = basis_index(x, y, orbital_a)
                            column = basis_index(x + dx, y + dy, orbital_b)
                            amplitude = block[orbital_a, orbital_b]
                            if column is not None and amplitude != 0.0:
                                rows.append(int(row))
                                columns.append(int(column))
                                values.append(complex(amplitude))
        # COO accumulation preserves collisions between distinct periodic images.
        result = sparse.coo_matrix((values, (rows, columns)),
                                   shape=(dimension, dimension), dtype=_COMPLEX)
        result.sum_duplicates()
        csr = result.tocsr()
        csr.sum_duplicates()
        # The hopping extraction must reconstruct a Hermitian physical Hamiltonian.
        error = float(sparse.linalg.norm(csr - csr.getH(), ord="fro"))
        if error > 1.0e-10:
            raise ValueError(f"Fourier-built {name} Hamiltonian is not Hermitian: {error:.17g}")
        return csr

    # Periodic and open matrices share identical bulk hopping coefficients.
    hamiltonian_periodic = assemble(True)
    hamiltonian_open = assemble(False)
    coordinates: list[list[float]] = []
    cell_coordinates: list[list[float]] = []
    for x in range(nx):
        for y in range(ny):
            cell_position = x * lattice[:, 0] + y * lattice[:, 1]
            for orbital in range(2):
                # Each orbital coordinate includes its physical displacement within the cell.
                position = cell_position + offsets[orbital]
                coordinates.append([float(position[0]), float(position[1])])
                cell_coordinates.append([float(x), float(y)])
    return LatticeModel(
        name=name,
        nx=nx,
        ny=ny,
        hamiltonian_periodic=hamiltonian_periodic,
        hamiltonian_open=hamiltonian_open,
        coordinates=np.asarray(coordinates, dtype=_FLOAT),
        cell_coordinates=np.asarray(cell_coordinates, dtype=_FLOAT),
        lattice_vectors=lattice,
        orbital_offsets=offsets,
        fermi_energy=0.0,
        metadata={} if metadata is None else dict(metadata),
    )


def build_qwz_model(nx: int, ny: int, mass: float) -> LatticeModel:
    """Build periodic and open QWZ samples from the exact Bloch Hamiltonian."""
    # For the QWZ model, positive unit vectors define a right-handed square lattice.
    lattice = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=_FLOAT)
    # Both QWZ orbitals occupy the same cell center, as encoded by its two-component Bloch basis.
    offsets = np.zeros((2, 2), dtype=_FLOAT)
    return _bloch_fourier_model(
        "QWZ",
        nx,
        ny,
        lambda kx, ky: qwz_bloch_hamiltonian(kx, ky, mass),
        displacement_set=((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)),
        lattice_vectors=lattice,
        orbital_offsets=offsets,
        metadata={"mass": float(mass), "bloch_formula": "sin(kx)sx+sin(ky)sy+(u+cos(kx)+cos(ky))sz"},
    )


def build_haldane_model(
    nx: int,
    ny: int,
    *,
    t1: float = 1.0,
    t2: float = 0.15,
    phi: float = np.pi / 2.0,
    mass: float = 0.0,
) -> LatticeModel:
    """Build periodic and open honeycomb Haldane samples from the Bloch model."""
    # These primitive vectors have positive oriented area, fixing the physical x-y orientation.
    lattice = np.column_stack((np.array([np.sqrt(3.0) / 2.0, 1.5]),
                               np.array([-np.sqrt(3.0) / 2.0, 1.5])))
    # A and B sublattice orbitals are offset by one nearest-neighbor bond.
    offsets = np.array([[0.0, 0.0], [0.0, -1.0]], dtype=_FLOAT)
    displacement_set = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    return _bloch_fourier_model(
        "Haldane",
        nx,
        ny,
        lambda k1, k2: haldane_bloch_hamiltonian(
            k1, k2, t1=t1, t2=t2, phi=phi, mass=mass
        ),
        displacement_set=displacement_set,
        lattice_vectors=lattice,
        orbital_offsets=offsets,
        metadata={
            "t1": float(t1),
            "t2": float(t2),
            "phi": float(phi),
            "mass": float(mass),
            "analytic_mass_boundary": 3.0 * np.sqrt(3.0) * abs(float(t2) * np.sin(float(phi))),
            "bloch_formula": "Haldane honeycomb with real NN and complex NNN hoppings",
        },
    )


def validate_periodic_bloch_reconstruction(model: LatticeModel,
                                           bloch_hamiltonian: Callable[[float, float], ArrayLike]) -> float:
    """Compare full Bloch matrices reconstructed from the periodic real-space H.

    Comparing eigenvalue lists alone is insufficient: H(k) and H(-k) can have
    identical spectra while carrying opposite orientation-sensitive Chern data.
    """
    maximum_matrix_error = 0.0
    n_orbitals = model.n_orbitals
    n_cells = model.n_cells
    periodic_hamiltonian = model.hamiltonian_periodic.toarray()

    for ix in range(model.nx):
        for iy in range(model.ny):
            # Allowed torus momenta make the cell-periodic Fourier vectors exact eigen-sectors.
            kx = 2.0 * np.pi * ix / model.nx
            ky = 2.0 * np.pi * iy / model.ny
            bloch_vectors = np.zeros((model.n_basis, n_orbitals), dtype=_COMPLEX)
            for basis_index in range(model.n_basis):
                cell_x, cell_y = model.cell_coordinates[basis_index]
                orbital = basis_index % n_orbitals
                # The phase uses the cell coordinate; orbital embedding remains in the real-space position operator.
                bloch_vectors[basis_index, orbital] = np.exp(1.0j * (kx * cell_x + ky * cell_y)) / np.sqrt(n_cells)
            # Projecting H onto these normalized Bloch vectors recovers the full matrix, not just its bands.
            reconstructed = bloch_vectors.conj().T @ periodic_hamiltonian @ bloch_vectors
            reference = np.asarray(bloch_hamiltonian(kx, ky), dtype=_COMPLEX)
            if reference.shape != (n_orbitals, n_orbitals):
                raise ValueError("Bloch reference matrix has an unexpected orbital dimension")
            maximum_matrix_error = max(
                maximum_matrix_error,
                float(np.max(np.abs(reconstructed - reference))),
            )
    return maximum_matrix_error


def run_stage4_validation(
    output_path: str | Path | None = None,
    *,
    include_finite_size: bool = True,
) -> dict[str, Any]:
    """Run reproducible QWZ/Haldane/trivial checks and enforce signed agreement.

    Set ``include_finite_size=False`` for a faster acceptance-suite run; the
    standalone module uses the default full finite-size convergence sweep.
    """
    report: dict[str, Any] = {
        "stage": 4,
        "status": "SCIENTIFIC_GATE_FAILED_DISCREPANCY_REPORTED",
        "units": {"hbar": 1, "energy": "eV", "length": "lattice units"},
        "references": {
            "Bianco_Resta_2011": {
                "citation": "R. Bianco and R. Resta, Phys. Rev. B 84, 241106(R) (2011)",
                "doi": "10.1103/PhysRevB.84.241106"
            },
            "Baue_Marrazzo_2024": {
                "citation": "N. Baue and A. Marrazzo, Phys. Rev. B 109, 014206 (2024)",
                "doi": "10.1103/PhysRevB.109.014206",
                "arxiv": "2310.15783"
            },
            "Toniolo_2022": {
                "citation": "D. Toniolo, Lett. Math. Phys. 112, 126 (2022)",
                "doi": "10.1007/s11005-022-01602-6",
                "note": "The paper explicitly documents a Chern-sign convention that differs from another common convention."
            },
            "Bott_Hastings_Loring_2010": {
                "citation": "M. B. Hastings and T. A. Loring, J. Math. Phys. 51, 015214 (2010)",
                "doi": "10.1063/1.3274817"
            },
            "Spectral_localizer_2020": {
                "citation": "T. A. Loring and H. Schulz-Baldes, J. Noncommut. Geom. 14, 1-23 (2020)",
                "doi": "10.4171/JNCG/357"
            },
            "QWZ_2006": {
                "citation": "X.-L. Qi, Y.-S. Wu, and S.-C. Zhang, Phys. Rev. B 74, 085308 (2006)",
                "doi": "10.1103/PhysRevB.74.085308"
            },
            "Haldane_1988": {
                "citation": "F. D. M. Haldane, Phys. Rev. Lett. 61, 2015 (1988)",
                "doi": "10.1103/PhysRevLett.61.2015"
            }
        },
        "conventions": {
            "bott": "+(1/2pi) Im Tr Log(Uy Ux Uy^dag Ux^dag), marker-compatible orientation",
            "bianco_resta": "-(4pi/A_cell) Im diag(P X (I-P) Y P), published sign",
            "periodic_lcm": "-(1/2pi) Im diag([P_b1,P_b2] P_Gamma), Baue-Marrazzo 2024",
            "localizer": "+(1/2) signature with top-right kappa(X+iY), marker-compatible orientation",
            "fhs": "+ clockwise plaquette Arg/(2pi) for A=i<u|grad u>",
        },
        "models": {},
        "discrepancies": [],
        "notes": [],
    }

    # The QWZ model is sampled on a square torus and an equal-size open patch.
    qwz_rows: dict[str, Any] = {}
    for mass in (-3.0, -1.0, 1.0, 3.0):
        model = build_qwz_model(10, 10, mass)
        bloch_chern, bloch_gap, fhs_raw = bloch_chern_fhs(
            lambda kx, ky, u=mass: qwz_bloch_hamiltonian(kx, ky, u), mesh_size=51
        )
        bott = bott_index(model.hamiltonian_periodic, model.fractional_coordinates,
                          model.nx, model.ny, model.fermi_energy)
        periodic_marker = periodic_local_chern_marker(
            model.hamiltonian_periodic, model.coordinates, model.nx, model.ny,
            model.lattice_vectors, model.fermi_energy
        )
        open_marker = bianco_resta_local_chern_marker(
            model.hamiltonian_open, model.coordinates, model.fermi_energy,
            unit_cell_area=model.unit_cell_area
        )
        open_bulk = bulk_average_marker(open_marker.marker, model.cell_coordinates,
                                        model.nx, model.ny, trim_cells=2)
        localizer = scan_localizer_kappa(
            model.hamiltonian_open, model.coordinates,
            point=np.mean(model.coordinates, axis=0), fermi_energy=model.fermi_energy,
            kappas=(0.05, 0.1, 0.2, 0.3),
        )
        reconstruction_error = validate_periodic_bloch_reconstruction(
            model, lambda kx, ky, u=mass: qwz_bloch_hamiltonian(kx, ky, u)
        )
        qwz_rows[str(mass)] = {
            "bloch_fhs_integer": bloch_chern,
            "bloch_fhs_raw": fhs_raw,
            "analytic_chern": qwz_analytic_chern(mass),
            "bloch_min_direct_gap_eV": bloch_gap,
            "bott": bott.to_dict(),
            "periodic_lcm_integrated_marker": periodic_marker.integrated_marker,
            "periodic_lcm_min_overlap_singular_value": periodic_marker.min_overlap_singular_value,
            "bianco_resta_open_bulk_average": open_bulk,
            "bianco_resta_open_total_marker": open_marker.total_marker,
            "localizer_scan": localizer.to_dict(),
            "bloch_reconstruction_max_matrix_error_eV": reconstruction_error,
            "analytic_phase_expectation": (
                "nontrivial |C|=1" if 0.0 < abs(mass) < 2.0 else "trivial C=0"
            ),
        }

        # Record any signed disagreement across analytic, Bloch, and real-space diagnostics.
        candidates = {
            "analytic_QWZ": qwz_analytic_chern(mass),
            "Bloch_FHS": bloch_chern,
            "Bott": bott.index,
            "periodic_Baue_Marrazzo_LCM": int(np.rint(periodic_marker.integrated_marker)),
            "Bianco_Resta_OBC_bulk": int(np.rint(open_bulk)),
            "spectral_localizer": localizer.stable_index,
        }
        defined_values = {name: value for name, value in candidates.items() if value is not None}
        if len(defined_values) != len(candidates) or len(set(defined_values.values())) > 1:
            report["discrepancies"].append({
                "model": "QWZ",
                "mass": mass,
                "indices": candidates,
                "description": "Signed analytic, Bloch, and real-space diagnostics disagree.",
            })

    report["models"]["QWZ"] = qwz_rows

    # These high-symmetry momenta are the exact QWZ band-touching points at its phase boundaries.
    qwz_boundary_gaps = {
        "u=-2": direct_band_gap_at_points(
            lambda kx, ky: qwz_bloch_hamiltonian(kx, ky, -2.0), ((0.0, 0.0),)
        ),
        "u=0": direct_band_gap_at_points(
            lambda kx, ky: qwz_bloch_hamiltonian(kx, ky, 0.0), ((np.pi, 0.0), (0.0, np.pi))
        ),
        "u=2": direct_band_gap_at_points(
            lambda kx, ky: qwz_bloch_hamiltonian(kx, ky, 2.0), ((np.pi, np.pi),)
        ),
    }
    report["phase_boundary_gap_checks"] = {"QWZ": qwz_boundary_gaps}

    if include_finite_size:
        # Finite-size growth tests whether both local-marker normalizations approach the integer bulk invariant.
        finite_size_rows: list[dict[str, Any]] = []
        for size in (6, 8, 10, 12, 14, 16):
            model = build_qwz_model(size, size, -1.0)
            periodic_marker = periodic_local_chern_marker(
                model.hamiltonian_periodic, model.coordinates, size, size, model.lattice_vectors
            )
            open_marker = bianco_resta_local_chern_marker(
                model.hamiltonian_open, model.coordinates, unit_cell_area=model.unit_cell_area
            )
            retained_trim = max(1, size // 5)
            open_bulk = bulk_average_marker(
                open_marker.marker, model.cell_coordinates, size, size, trim_cells=retained_trim
            )
            torus_bott = bott_index(
                model.hamiltonian_periodic, model.fractional_coordinates, size, size
            )
            finite_size_rows.append({
                "linear_size": size,
                "sites": 2 * size * size,
                "bott_index": torus_bott.index,
                "periodic_local_marker": periodic_marker.integrated_marker,
                "open_bulk_marker": open_bulk,
                "open_total_marker": open_marker.total_marker,
            })
        report["finite_size_convergence_QWZ_u_minus_1"] = finite_size_rows

        # The Haldane marker is independently checked against increasing periodic and open supercell sizes.
        haldane_finite_size_rows: list[dict[str, Any]] = []
        for size in (6, 8, 10, 12, 14):
            model = build_haldane_model(size, size, t1=1.0, t2=0.15, phi=np.pi / 2.0, mass=0.2)
            periodic_marker = periodic_local_chern_marker(
                model.hamiltonian_periodic, model.coordinates, size, size, model.lattice_vectors
            )
            open_marker = bianco_resta_local_chern_marker(
                model.hamiltonian_open, model.coordinates, unit_cell_area=model.unit_cell_area
            )
            open_bulk = bulk_average_marker(
                open_marker.marker, model.cell_coordinates, size, size, trim_cells=2
            )
            torus_bott = bott_index(
                model.hamiltonian_periodic, model.fractional_coordinates, size, size
            )
            haldane_finite_size_rows.append({
                "linear_size": size,
                "sites": 2 * size * size,
                "bott_index": torus_bott.index,
                "periodic_local_marker": periodic_marker.integrated_marker,
                "open_bulk_marker": open_bulk,
                "open_total_marker": open_marker.total_marker,
            })
        report["finite_size_convergence_Haldane_M_0_2"] = haldane_finite_size_rows

    # The Haldane threshold is calculated directly from its valley Dirac masses.
    t2 = 0.15
    phi = np.pi / 2.0
    critical_mass = 3.0 * np.sqrt(3.0) * abs(t2 * np.sin(phi))
    haldane_rows: dict[str, Any] = {}
    for mass in (0.2, 1.0):
        model = build_haldane_model(12, 12, t1=1.0, t2=t2, phi=phi, mass=mass)
        bloch_chern, bloch_gap, fhs_raw = bloch_chern_fhs(
            lambda k1, k2, m=mass: haldane_bloch_hamiltonian(
                k1, k2, t1=1.0, t2=t2, phi=phi, mass=m
            ),
            mesh_size=51,
        )
        bott = bott_index(model.hamiltonian_periodic, model.fractional_coordinates,
                          model.nx, model.ny, model.fermi_energy)
        periodic_marker = periodic_local_chern_marker(
            model.hamiltonian_periodic, model.coordinates, model.nx, model.ny,
            model.lattice_vectors, model.fermi_energy
        )
        open_marker = bianco_resta_local_chern_marker(
            model.hamiltonian_open, model.coordinates, model.fermi_energy,
            unit_cell_area=model.unit_cell_area
        )
        open_bulk = bulk_average_marker(open_marker.marker, model.cell_coordinates,
                                        model.nx, model.ny, trim_cells=2)
        localizer = scan_localizer_kappa(
            model.hamiltonian_open, model.coordinates,
            point=np.mean(model.coordinates, axis=0), fermi_energy=model.fermi_energy,
            kappas=(0.05, 0.1, 0.2, 0.3),
        )
        reconstruction_error = validate_periodic_bloch_reconstruction(
            model, lambda k1, k2, m=mass: haldane_bloch_hamiltonian(
                k1, k2, t1=1.0, t2=t2, phi=phi, mass=m
            )
        )
        expected_nontrivial = abs(mass) < critical_mass
        haldane_rows[str(mass)] = {
            "bloch_fhs_integer": bloch_chern,
            "bloch_fhs_raw": fhs_raw,
            "bloch_min_direct_gap_eV": bloch_gap,
            "bott": bott.to_dict(),
            "periodic_lcm_integrated_marker": periodic_marker.integrated_marker,
            "periodic_lcm_min_overlap_singular_value": periodic_marker.min_overlap_singular_value,
            "bianco_resta_open_bulk_average": open_bulk,
            "bianco_resta_open_total_marker": open_marker.total_marker,
            "localizer_scan": localizer.to_dict(),
            "bloch_reconstruction_max_matrix_error_eV": reconstruction_error,
            "analytic_critical_mass_abs_eV": critical_mass,
            "analytic_expectation": "nontrivial |C|=1" if expected_nontrivial else "trivial C=0",
            "analytic_inequality_satisfied": bool(expected_nontrivial),
        }
        candidates = {
            "Bloch_FHS": bloch_chern,
            "Bott": bott.index,
            "periodic_Baue_Marrazzo_LCM": int(np.rint(periodic_marker.integrated_marker)),
            "Bianco_Resta_OBC_bulk": int(np.rint(open_bulk)),
            "spectral_localizer": localizer.stable_index,
        }
        defined_values = {name: value for name, value in candidates.items() if value is not None}
        if len(defined_values) != len(candidates) or len(set(defined_values.values())) > 1:
            report["discrepancies"].append({
                "model": "Haldane",
                "mass": mass,
                "indices": candidates,
                "description": "Signed analytic, Bloch, and real-space diagnostics disagree.",
            })
    report["models"]["Haldane"] = haldane_rows

    # With t2=0 the Haldane model has no time-reversal-breaking mass and is a trivial insulator for M!=0.
    trivial_haldane = build_haldane_model(10, 10, t1=1.0, t2=0.0, phi=phi, mass=0.2)
    trivial_haldane_bloch = lambda k1, k2: haldane_bloch_hamiltonian(
        k1, k2, t1=1.0, t2=0.0, phi=phi, mass=0.2
    )
    trivial_haldane_fhs = bloch_chern_fhs(trivial_haldane_bloch, mesh_size=51)[0]
    trivial_haldane_bott = bott_index(
        trivial_haldane.hamiltonian_periodic, trivial_haldane.fractional_coordinates,
        trivial_haldane.nx, trivial_haldane.ny
    )
    trivial_haldane_periodic_marker = periodic_local_chern_marker(
        trivial_haldane.hamiltonian_periodic, trivial_haldane.coordinates,
        trivial_haldane.nx, trivial_haldane.ny, trivial_haldane.lattice_vectors
    )
    trivial_haldane_open_marker = bianco_resta_local_chern_marker(
        trivial_haldane.hamiltonian_open, trivial_haldane.coordinates,
        unit_cell_area=trivial_haldane.unit_cell_area
    )
    trivial_haldane_open_bulk = bulk_average_marker(
        trivial_haldane_open_marker.marker, trivial_haldane.cell_coordinates,
        trivial_haldane.nx, trivial_haldane.ny, trim_cells=2
    )
    trivial_haldane_localizer = scan_localizer_kappa(
        trivial_haldane.hamiltonian_open, trivial_haldane.coordinates,
        point=np.mean(trivial_haldane.coordinates, axis=0), fermi_energy=0.0,
        kappas=(0.05, 0.1, 0.2, 0.3)
    )
    trivial_roundoff_scale = float(trivial_haldane.n_basis * np.finfo(_FLOAT).eps)
    report["trivial_limit_t2_zero"] = {
        "estimated_roundoff_scale": trivial_roundoff_scale,
        "bloch_fhs": trivial_haldane_fhs,
        "bott": trivial_haldane_bott.index,
        "periodic_marker": trivial_haldane_periodic_marker.integrated_marker,
        "open_bulk_marker": trivial_haldane_open_bulk,
        "open_total_marker": trivial_haldane_open_marker.total_marker,
        "localizer": trivial_haldane_localizer.stable_index,
        "minimum_localizer_gap": min(r.localizer_gap for r in trivial_haldane_localizer.records),
    }
    trivial_candidates = {
        "Bloch_FHS": trivial_haldane_fhs,
        "Bott": trivial_haldane_bott.index,
        "periodic_marker_rounded": int(np.rint(trivial_haldane_periodic_marker.integrated_marker)),
        "open_marker_rounded": int(np.rint(trivial_haldane_open_bulk)),
        "localizer": trivial_haldane_localizer.stable_index,
    }
    if (set(trivial_candidates.values()) != {0}
            or abs(trivial_haldane_periodic_marker.integrated_marker) > trivial_roundoff_scale
            or abs(trivial_haldane_open_bulk) > trivial_roundoff_scale):
        report["discrepancies"].append({
            "model": "Haldane_t2_zero",
            "indices": trivial_candidates,
            "description": "At the t2=0 trivial limit, one or more diagnostics did not converge to zero.",
        })

    # Opposite honeycomb valleys close at opposite signs of the staggered sublattice mass.
    report["phase_boundary_gap_checks"]["Haldane"] = {
        "M=+Mcrit": direct_band_gap_at_points(
            lambda k1, k2: haldane_bloch_hamiltonian(
                k1, k2, t1=1.0, t2=t2, phi=phi, mass=critical_mass
            ),
            ((2.0 * np.pi / 3.0, -2.0 * np.pi / 3.0),),
        ),
        "M=-Mcrit": direct_band_gap_at_points(
            lambda k1, k2: haldane_bloch_hamiltonian(
                k1, k2, t1=1.0, t2=t2, phi=phi, mass=-critical_mass
            ),
            ((-2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0),),
        ),
        "Mcrit_eV": float(critical_mass),
    }

    # The QWZ mass u=3 and the Haldane mass outside its valley threshold are trivial checks.
    report["trivial_validation"] = {
        "QWZ_u_3_Bott": qwz_rows["3.0"]["bott"]["index"],
        "QWZ_u_3_localizer": qwz_rows["3.0"]["localizer_scan"]["stable_index"],
        "QWZ_u_3_periodic_marker": qwz_rows["3.0"]["periodic_lcm_integrated_marker"],
        "Haldane_M_1_Bott": haldane_rows["1.0"]["bott"]["index"],
        "Haldane_M_1_localizer": haldane_rows["1.0"]["localizer_scan"]["stable_index"],
        "Haldane_M_1_periodic_marker": haldane_rows["1.0"]["periodic_lcm_integrated_marker"],
        "Haldane_t2_zero_Bott": trivial_haldane_bott.index,
        "Haldane_t2_zero_localizer": trivial_haldane_localizer.stable_index,
        "Haldane_t2_zero_periodic_marker": trivial_haldane_periodic_marker.integrated_marker,
        "Haldane_t2_zero_open_bulk_marker": trivial_haldane_open_bulk,
    }
    report["notes"].extend([
        "The standard Bianco-Resta Cartesian-position marker is evaluated on open finite patches; its full-flake sum is expected to vanish because boundary contributions compensate the bulk.",
        "The periodic marker is implemented separately using the Baue-Marrazzo 2024 PBC construction, not by applying sawtooth Cartesian coordinates to the OBC formula.",
        "The Bott index is evaluated on periodic tori. The spectral localizer is evaluated on finite-volume open restrictions of the same periodic bulk Hamiltonian, at the sample center.",
        "The original QALC draft used a Bott commutator order and localizer Y-block orientation opposite to the published Bianco--Resta marker convention. The ordered product and localizer coordinate orientation are now explicitly harmonized; no diagnostic output is negated after computation.",
    ])

    # A global pass is forbidden while any benchmark exhibits a formula-level discrepancy.
    if not report["discrepancies"]:
        report["status"] = "PASS"
    else:
        report["status"] = "SCIENTIFIC_GATE_FAILED_DISCREPANCY_REPORTED"

    if output_path is not None:
        destination = Path(output_path)
        destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    output = Path("topology_validation.json")
    result = run_stage4_validation(output)
    print(json.dumps({
        "stage": result["stage"],
        "status": result["status"],
        "discrepancies": result["discrepancies"],
        "trivial_validation": result["trivial_validation"],
        "output": str(output.resolve()),
    }, indent=2, allow_nan=False))
