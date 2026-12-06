"""QALC Stage 5: spinful honeycomb models and time-reversal topology.

Units: hbar = 1, energies in eV, lengths in lattice units.  Spin is represented
by Pauli matrices with eigenvalues +/-1 for the normalized operator 2 S_z / hbar.
No implicit unit conversions are performed.

The module builds four-band-per-cell honeycomb Hamiltonians in the basis
(A-up, A-down, B-up, B-down), audits time-reversal symmetry, computes the
charge Bott index, and computes the spin Bott index from the projected-spin
spectral decomposition.  The projected-spin gap is checked explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg, sparse
from scipy.sparse import csr_matrix

from topology import BottResult, bott_index, occupied_subspace, haldane_bloch_hamiltonian


_COMPLEX = np.complex128
_FLOAT = np.float64


@dataclass(frozen=True)
class SpinfulLatticeModel:
    """Periodic and open real-space spinful honeycomb model.

    Each spatial orbital is followed by two spin basis states, so the matrix
    dimension is exactly twice the corresponding spinless basis dimension.
    """

    name: str
    nx: int
    ny: int
    hamiltonian_periodic: csr_matrix
    hamiltonian_open: csr_matrix
    coordinates: NDArray[np.float64]
    fractional_coordinates: NDArray[np.float64]
    cell_coordinates: NDArray[np.float64]
    lattice_vectors: NDArray[np.float64]
    orbital_offsets: NDArray[np.float64]
    metadata: dict[str, Any]

    @property
    def n_spinless_sites(self) -> int:
        return int(2 * self.nx * self.ny)

    @property
    def dimension(self) -> int:
        return int(self.hamiltonian_periodic.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.nx * self.ny)


def _finite_parameters(values: Sequence[float], names: Sequence[str]) -> tuple[float, ...]:
    """Require finite scalar parameters before constructing a Hamiltonian."""
    converted = tuple(float(value) for value in values)
    if len(converted) != len(names):
        raise ValueError("parameter and name counts differ")
    for value, name in zip(converted, names):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    return converted


def spinful_honeycomb_bloch(
    k1: float,
    k2: float,
    *,
    t1: float = 1.0,
    lambda_so: float = 0.06,
    lambda_r: float = 0.0,
    mass: float = 0.0,
    haldane_t2: float = 0.0,
    haldane_phi: float = np.pi / 2.0,
) -> NDArray[np.complex128]:
    """Four-band Kane--Mele/Haldane Bloch Hamiltonian.

    Basis: (A-up, A-down, B-up, B-down).  Intrinsic SOC has opposite
    imaginary next-nearest-neighbor amplitudes for the two spin sectors.
    Rashba SOC is the nearest-neighbor i lambda_R (s x d)_z term.  The
    spin-independent Haldane term breaks time reversal when nonzero.
    """
    k1v, k2v, t1v, lsv, lrv, mv, t2v, phiv = _finite_parameters(
        (k1, k2, t1, lambda_so, lambda_r, mass, haldane_t2, haldane_phi),
        ("k1", "k2", "t1", "lambda_so", "lambda_r", "mass", "haldane_t2", "haldane_phi"),
    )

    # Pauli matrices act on the two physical spin states at each honeycomb orbital.
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=_COMPLEX)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=_COMPLEX)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=_COMPLEX)
    spin_identity = np.eye(2, dtype=_COMPLEX)

    # The three nearest-neighbor translations reproduce the Haldane off-diagonal factor.
    nn_translations = ((0, 0), (1, 0), (0, 1))
    nn_displacements = (
        np.array([0.0, -1.0]),
        np.array([np.sqrt(3.0) / 2.0, 0.5]),
        np.array([-np.sqrt(3.0) / 2.0, 0.5]),
    )

    # The nearest-neighbor hopping and Rashba matrices occupy the A-to-B block.
    ab_block = np.zeros((2, 2), dtype=_COMPLEX)
    for (dx, dy), displacement in zip(nn_translations, nn_displacements):
        # The phase records the Bravais-cell displacement of the B orbital.
        phase = np.exp(1.0j * (k1v * dx + k2v * dy))
        # The Rashba vector product is s_x d_y - s_y d_x for an oriented bond.
        rashba_spin = 1.0j * lrv * (sx * displacement[1] - sy * displacement[0])
        # Each directed A-to-B bond contributes scalar hopping plus spin mixing.
        ab_block += phase * (-t1v * spin_identity + rashba_spin)

    # This trigonometric factor is the oriented sum of the three honeycomb NNN paths.
    nnn_orientation = (
        math.sin(k1v) - math.sin(k2v) + math.sin(k2v - k1v)
    )
    # Intrinsic SOC gives opposite sublattice masses to opposite spin projections.
    intrinsic_mass = -2.0 * lsv * nnn_orientation
    # The Haldane term gives the same sublattice mass to both spin projections.
    haldane_mass = -2.0 * t2v * math.sin(phiv) * nnn_orientation
    # The real part of the Haldane NNN hopping shifts both sublattices equally.
    scalar_shift = 2.0 * t2v * math.cos(phiv) * (
        math.cos(k1v) + math.cos(k2v) + math.cos(k2v - k1v)
    )

    # The A-sublattice block receives the positive sublattice and spin-orbit masses.
    aa_block = (scalar_shift + mv + haldane_mass) * spin_identity + intrinsic_mass * sz
    # The B-sublattice block receives the opposite sublattice and spin-orbit masses.
    bb_block = (scalar_shift - mv - haldane_mass) * spin_identity - intrinsic_mass * sz

    # The full matrix is Hermitian because the reverse B-to-A block is the adjoint.
    hamiltonian = np.block([
        [aa_block, ab_block],
        [ab_block.conj().T, bb_block],
    ])
    hermiticity_error = float(np.linalg.norm(hamiltonian - hamiltonian.conj().T, ord="fro"))
    if hermiticity_error > 1.0e-13:
        raise AssertionError(f"spinful Bloch Hamiltonian is not Hermitian: {hermiticity_error:.3e}")
    return np.asarray(hamiltonian, dtype=_COMPLEX)


def _spinful_fourier_model(
    name: str,
    nx: int,
    ny: int,
    bloch_hamiltonian: Callable[[float, float], ArrayLike],
    *,
    metadata: dict[str, Any],
) -> SpinfulLatticeModel:
    """Fourier-transform a finite-range four-band Bloch model to real space."""
    if isinstance(nx, bool) or isinstance(ny, bool) or int(nx) < 4 or int(ny) < 4:
        raise ValueError("nx and ny must be integers of at least four")
    nxv, nyv = int(nx), int(ny)

    # The two Bravais vectors and two orbital offsets match Stage 4's Haldane convention.
    lattice_vectors = np.column_stack((
        np.array([np.sqrt(3.0) / 2.0, 1.5]),
        np.array([-np.sqrt(3.0) / 2.0, 1.5]),
    ))
    orbital_offsets = np.array([[0.0, 0.0], [0.0, -1.0]], dtype=_FLOAT)

    # Nine integer translations contain the nearest- and next-nearest-neighbor terms.
    displacements = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    # The finite torus samples a uniform reciprocal mesh for exact discrete Fourier inversion.
    k1_values = 2.0 * np.pi * np.arange(nxv, dtype=_FLOAT) / float(nxv)
    k2_values = 2.0 * np.pi * np.arange(nyv, dtype=_FLOAT) / float(nyv)

    # Every matrix-valued hopping coefficient is extracted with the inverse Fourier phase.
    hopping_blocks: dict[tuple[int, int], NDArray[np.complex128]] = {}
    for dx, dy in displacements:
        # Four internal basis states correspond to two orbitals and two spin projections.
        block = np.zeros((4, 4), dtype=_COMPLEX)
        for k1v in k1_values:
            for k2v in k2_values:
                # The Bloch matrix is weighted by the negative Fourier phase for this displacement.
                block += np.asarray(bloch_hamiltonian(float(k1v), float(k2v)), dtype=_COMPLEX) * np.exp(
                    -1.0j * (k1v * dx + k2v * dy)
                )
        # Averaging over the reciprocal grid gives the real-space cell-to-cell block.
        block /= float(nxv * nyv)
        if not bool(np.all(np.isfinite(block))):
            raise FloatingPointError("spinful Fourier hopping block contains NaN or infinity")
        hopping_blocks[(dx, dy)] = block

    def assemble(periodic: bool) -> csr_matrix:
        # Four states per cell are ordered A-up, A-down, B-up, B-down.
        dimension = 4 * nxv * nyv
        rows: list[int] = []
        columns: list[int] = []
        values: list[complex] = []

        def cell_index(x: int, y: int) -> int | None:
            if periodic:
                x %= nxv
                y %= nyv
            elif not (0 <= x < nxv and 0 <= y < nyv):
                return None
            return x * nyv + y

        # Each cell block is inserted as a directed matrix block without overwriting duplicates.
        for x in range(nxv):
            for y in range(nyv):
                source_cell = cell_index(x, y)
                for (dx, dy), block in hopping_blocks.items():
                    destination_cell = cell_index(x + dx, y + dy)
                    if destination_cell is None:
                        continue
                    # Each block element maps one of the four internal orbital-spin basis states.
                    for internal_i in range(4):
                        row = 4 * int(source_cell) + internal_i
                        for internal_j in range(4):
                            amplitude = block[internal_i, internal_j]
                            if amplitude != 0.0:
                                rows.append(row)
                                columns.append(4 * int(destination_cell) + internal_j)
                                values.append(complex(amplitude))

        # COO duplicate summation retains distinct periodic bonds that meet at one matrix entry.
        result = sparse.coo_matrix((values, (rows, columns)), shape=(dimension, dimension), dtype=_COMPLEX)
        result.sum_duplicates()
        matrix = result.tocsr()
        matrix.sum_duplicates()
        # Hermiticity is required before this matrix can represent a physical Hamiltonian.
        error = float(sparse.linalg.norm(matrix - matrix.getH(), ord="fro"))
        if error > 1.0e-10:
            raise ValueError(f"Fourier-built {name} matrix is not Hermitian: {error:.17g}")
        return matrix

    # The same bulk hopping coefficients are used for periodic and open geometries.
    hamiltonian_periodic = assemble(True)
    hamiltonian_open = assemble(False)

    # Physical orbital positions are repeated for the two spin states at each spatial site.
    coordinates: list[list[float]] = []
    fractional_coordinates: list[list[float]] = []
    cell_coordinates: list[list[float]] = []
    for x in range(nxv):
        for y in range(nyv):
            cell_vector = x * lattice_vectors[:, 0] + y * lattice_vectors[:, 1]
            for orbital in range(2):
                # The physical basis coordinate includes the A/B displacement inside its cell.
                physical_position = cell_vector + orbital_offsets[orbital]
                # The fractional coordinate records the cell plus the physical orbital offset.
                fractional_position = np.array([float(x), float(y)]) + (
                    orbital_offsets[orbital] @ np.linalg.inv(lattice_vectors).T
                )
                for _spin in range(2):
                    coordinates.append([float(physical_position[0]), float(physical_position[1])])
                    fractional_coordinates.append([float(fractional_position[0]), float(fractional_position[1])])
                    cell_coordinates.append([float(x), float(y)])

    return SpinfulLatticeModel(
        name=name,
        nx=nxv,
        ny=nyv,
        hamiltonian_periodic=hamiltonian_periodic,
        hamiltonian_open=hamiltonian_open,
        coordinates=np.asarray(coordinates, dtype=_FLOAT),
        fractional_coordinates=np.asarray(fractional_coordinates, dtype=_FLOAT),
        cell_coordinates=np.asarray(cell_coordinates, dtype=_FLOAT),
        lattice_vectors=lattice_vectors,
        orbital_offsets=orbital_offsets,
        metadata=dict(metadata),
    )


def build_kane_mele_model(
    nx: int,
    ny: int,
    *,
    t1: float = 1.0,
    lambda_so: float = 0.06,
    lambda_r: float = 0.0,
    mass: float = 0.0,
) -> SpinfulLatticeModel:
    """Build the Kane--Mele model with intrinsic and optional Rashba SOC."""
    # The intrinsic spin-orbit term reverses its imaginary NNN phase under spin reversal.
    bloch = lambda k1, k2: spinful_honeycomb_bloch(
        k1, k2, t1=t1, lambda_so=lambda_so, lambda_r=lambda_r, mass=mass
    )
    return _spinful_fourier_model(
        "Kane-Mele",
        nx,
        ny,
        bloch,
        metadata={
            "t1": float(t1),
            "lambda_so": float(lambda_so),
            "lambda_r": float(lambda_r),
            "mass": float(mass),
            "haldane_t2": 0.0,
            "time_reversal_expected": True,
            "symmetry_class": "AII",
        },
    )


def build_rashba_only_model(
    nx: int,
    ny: int,
    lambda_r: float,
    *,
    t1: float = 1.0,
    mass: float = 0.0,
) -> SpinfulLatticeModel:
    """Build a honeycomb model with NN hopping and Rashba SOC but no intrinsic SOC."""
    # Intrinsic and Haldane SOC are explicitly set to zero in the Rashba-only model.
    bloch = lambda k1, k2: spinful_honeycomb_bloch(
        k1, k2, t1=t1, lambda_so=0.0, lambda_r=lambda_r, mass=mass
    )
    return _spinful_fourier_model(
        "Rashba-only",
        nx,
        ny,
        bloch,
        metadata={
            "t1": float(t1),
            "lambda_so": 0.0,
            "lambda_r": float(lambda_r),
            "mass": float(mass),
            "haldane_t2": 0.0,
            "time_reversal_expected": True,
            "symmetry_class": "AII",
        },
    )


def build_spin_selective_haldane_model(
    nx: int,
    ny: int,
    *,
    t1: float = 1.0,
    t2: float = 0.15,
    phi: float = np.pi / 2.0,
    mass: float = 0.0,
    spectator_energy: float = 5.0,
) -> SpinfulLatticeModel:
    """Build a spin-polarized Haldane copy plus an empty atomic spin spectator.

    This deliberately spin-selective TRS-breaking benchmark has a single active
    occupied Haldane band, so its total charge Chern number changes by +/-1,
    rather than +/-2 as it would for two identical spin copies.  The spectator
    orbital states sit at ``spectator_energy`` and must remain above E_F=0.
    """
    t1v, t2v, phiv, massv, spectator = _finite_parameters(
        (t1, t2, phi, mass, spectator_energy),
        ("t1", "t2", "phi", "mass", "spectator_energy"),
    )
    if spectator <= 0.0:
        raise ValueError("spectator_energy must be positive so the spectator stays empty")

    def bloch(k1: float, k2: float) -> NDArray[np.complex128]:
        # The active up-spin sector is the ordinary two-band Haldane Hamiltonian.
        active = haldane_bloch_hamiltonian(
            k1, k2, t1=t1v, t2=t2v, phi=phiv, mass=massv
        )
        # The down-spin spectator is a flat positive-energy doublet with no occupied states.
        result = np.zeros((4, 4), dtype=_COMPLEX)
        result[np.ix_((0, 2), (0, 2))] = active
        result[1, 1] = spectator
        result[3, 3] = spectator
        return result

    # Fourier inversion uses the same honeycomb orbital positions and cell convention as Kane--Mele.
    model = _spinful_fourier_model(
        "Spin-selective Haldane",
        nx,
        ny,
        bloch,
        metadata={
            "t1": t1v,
            "t2": t2v,
            "phi": phiv,
            "mass": massv,
            "spectator_energy": spectator,
            "analytic_mass_boundary": 3.0 * np.sqrt(3.0) * abs(t2v * math.sin(phiv)),
            "time_reversal_expected": False,
            "symmetry_class": "A",
            "filling_note": "one active Haldane valence band per cell; spin-down spectator empty",
        },
    )
    return model


def spin_z_operator(n_spinless_sites: int) -> NDArray[np.complex128]:
    """Return normalized 2 S_z / hbar in the site-major spin basis."""
    if isinstance(n_spinless_sites, bool) or int(n_spinless_sites) <= 0:
        raise ValueError("n_spinless_sites must be a positive integer")
    # Each spatial orbital carries one up-spin and one down-spin basis state.
    return np.diag(np.tile(np.array([1.0, -1.0]), int(n_spinless_sites))).astype(_COMPLEX)


def time_reversal_unitary(n_spinless_sites: int) -> NDArray[np.complex128]:
    """Return the unitary part U_T of the antiunitary operator T=U_T K."""
    if isinstance(n_spinless_sites, bool) or int(n_spinless_sites) <= 0:
        raise ValueError("n_spinless_sites must be a positive integer")
    # For spin one-half, the unitary spin-flip matrix is i s_y on every spatial orbital.
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=_COMPLEX)
    return np.kron(np.eye(int(n_spinless_sites), dtype=_COMPLEX), 1.0j * sy)


def time_reversal_symmetry_residual(hamiltonian: ArrayLike | sparse.spmatrix) -> float:
    """Return ||U_T H* U_T^dagger - H||_F / max(1, ||H||_F)."""
    matrix = np.asarray(hamiltonian.toarray() if sparse.issparse(hamiltonian) else hamiltonian,
                        dtype=_COMPLEX)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] % 2:
        raise ValueError("spinful Hamiltonian must be square with an even dimension")
    if not bool(np.all(np.isfinite(matrix))):
        raise ValueError("Hamiltonian contains NaN or infinity")
    # The basis contains one spin doublet for every spatial orbital.
    unitary = time_reversal_unitary(matrix.shape[0] // 2)
    # Antiunitary time reversal complex-conjugates H before applying its unitary spin flip.
    transformed = unitary @ matrix.conj() @ unitary.conj().T
    # Relative Frobenius residual measures exact time-reversal covariance.
    return float(np.linalg.norm(transformed - matrix, ord="fro") / max(1.0, np.linalg.norm(matrix, ord="fro")))


@dataclass(frozen=True)
class ChargeChernAudit:
    """Charge-Chern result with an explicit distinction between zero and undefined."""

    chern: int
    defined: bool
    time_reversal_residual: float
    spectral_gap: float | None
    reason: str | None
    bott: BottResult | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chern": self.chern,
            "defined": self.defined,
            "time_reversal_residual": self.time_reversal_residual,
            "spectral_gap": self.spectral_gap,
            "reason": self.reason,
            "bott": None if self.bott is None else self.bott.to_dict(),
        }


def audit_time_reversal_charge_chern(
    model: SpinfulLatticeModel,
    *,
    fermi_energy: float = 0.0,
    symmetry_tolerance: float = 1.0e-10,
) -> ChargeChernAudit:
    """Audit a TRS model's charge Chern invariant; a gapless model is marked undefined.

    Time reversal forces the charge Chern number to vanish whenever an insulating
    occupied subspace exists.  For a gapless model, the returned symmetry-forced
    value is still zero, but ``defined`` is false and no insulating invariant is claimed.
    """
    residual = time_reversal_symmetry_residual(model.hamiltonian_periodic)
    if residual > symmetry_tolerance:
        raise ValueError(
            f"Hamiltonian is not time-reversal invariant: residual={residual:.3e}"
        )
    try:
        result = bott_index(
            model.hamiltonian_periodic,
            model.fractional_coordinates,
            model.nx,
            model.ny,
            fermi_energy,
        )
    except ValueError as exc:
        # The symmetry constraint is exact, but a gapless Fermi level has no band invariant.
        return ChargeChernAudit(0, False, residual, None, str(exc), None)
    if not result.defined:
        # A singular torus compression does not produce a defined Bott/Chern integer.
        return ChargeChernAudit(0, False, residual, result.occupied_gap,
                                result.reason, result)
    if result.index != 0:
        raise AssertionError(
            "BUG: a time-reversal-invariant spinful model produced nonzero charge Chern"
        )
    return ChargeChernAudit(0, True, residual, result.occupied_gap, None, result)


@dataclass(frozen=True)
class SpinBottResult:
    """Spin Bott and Z2 invariant with charge and projected-spin gap diagnostics."""

    spin_bott: int | None
    z2: int | None
    defined: bool
    spin_gap: float
    charge_gap: float
    plus_bott: BottResult | None
    minus_bott: BottResult | None
    time_reversal_residual: float
    reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "spin_bott": self.spin_bott,
            "z2": self.z2,
            "defined": self.defined,
            "spin_gap": self.spin_gap,
            "charge_gap": self.charge_gap,
            "plus_bott": None if self.plus_bott is None else self.plus_bott.to_dict(),
            "minus_bott": None if self.minus_bott is None else self.minus_bott.to_dict(),
            "time_reversal_residual": self.time_reversal_residual,
            "reason": self.reason,
            "formulation": "Huang-Liu spin Bott: Bs=(B_plus-B_minus)/2; Z2=Bs mod 2",
        }


def spin_bott_z2(
    model: SpinfulLatticeModel,
    *,
    fermi_energy: float = 0.0,
    spin_gap_tolerance: float = 1.0e-8,
    symmetry_tolerance: float = 1.0e-10,
    integer_tolerance: float = 1.0e-6,
) -> SpinBottResult:
    """Compute the Z2 index from the spin Bott index.

    The occupied projector is compressed with normalized S_z.  Positive and
    negative spectral subspaces of P S_z P define P_+ and P_-.  Their Bott
    indices give B_s=(B_+-B_-)/2; the parity is the Z2 invariant.  The method
    requires both a Fermi gap and a projected-spin spectral gap.
    """
    if not math.isfinite(spin_gap_tolerance) or spin_gap_tolerance <= 0.0:
        raise ValueError("spin_gap_tolerance must be finite and strictly positive")
    if not math.isfinite(integer_tolerance) or integer_tolerance <= 0.0:
        raise ValueError("integer_tolerance must be finite and strictly positive")

    # A Z2 spin-Bott label is only assigned after verifying the Hamiltonian's time-reversal symmetry.
    trs_residual = time_reversal_symmetry_residual(model.hamiltonian_periodic)
    if trs_residual > symmetry_tolerance:
        return SpinBottResult(None, None, False, 0.0, 0.0, None, None,
                              trs_residual, "Hamiltonian does not preserve spinful time reversal")

    try:
        # The Fermi projector exists only if occupied and empty states are separated by a gap.
        occupied = occupied_subspace(model.hamiltonian_periodic, fermi_energy)
    except ValueError as exc:
        return SpinBottResult(None, None, False, 0.0, 0.0, None, None,
                              trs_residual, f"occupied projector undefined: {exc}")

    # The spin operator is dimensionless 2 S_z / hbar in the site-major spin basis.
    spin_operator = spin_z_operator(model.n_spinless_sites)
    # The occupied frame represents the compressed operator P S_z P in an orthonormal basis.
    projected_spin = occupied.vectors.conj().T @ spin_operator @ occupied.vectors
    # Its eigenvalues determine whether the occupied states can be split into spin sectors.
    spin_eigenvalues, spin_eigenvectors = linalg.eigh(projected_spin, check_finite=True)
    spin_gap = float(np.min(np.abs(spin_eigenvalues)))
    if spin_gap <= spin_gap_tolerance:
        return SpinBottResult(None, None, False, spin_gap, occupied.spectral_gap,
                              None, None, trs_residual,
                              "projected-spin spectrum is not gapped around zero")

    # Positive projected-spin eigenvectors span the effective up-spin occupied subspace.
    positive_vectors = occupied.vectors @ spin_eigenvectors[:, spin_eigenvalues > 0.0]
    # Negative projected-spin eigenvectors span the effective down-spin occupied subspace.
    negative_vectors = occupied.vectors @ spin_eigenvectors[:, spin_eigenvalues < 0.0]
    if positive_vectors.shape[1] != negative_vectors.shape[1]:
        return SpinBottResult(None, None, False, spin_gap, occupied.spectral_gap,
                              None, None, trs_residual,
                              "time-reversal spin sectors have unequal occupied ranks")

    # Each spin-sector projector is embedded in the complete spinful Hilbert space.
    positive_projector = positive_vectors @ positive_vectors.conj().T
    negative_projector = negative_vectors @ negative_vectors.conj().T
    identity = np.eye(model.dimension, dtype=_COMPLEX)
    # These flattened spectrally gapped matrices have each selected projector as their occupied space.
    positive_flattened = identity - 2.0 * positive_projector
    negative_flattened = identity - 2.0 * negative_projector

    # The Stage 4 Bott implementation evaluates the same periodic position phases for either spin sector.
    plus_bott = bott_index(
        positive_flattened,
        model.fractional_coordinates,
        model.nx,
        model.ny,
        0.0,
    )
    minus_bott = bott_index(
        negative_flattened,
        model.fractional_coordinates,
        model.nx,
        model.ny,
        0.0,
    )
    if not plus_bott.defined or not minus_bott.defined:
        reason = plus_bott.reason if not plus_bott.defined else minus_bott.reason
        return SpinBottResult(None, None, False, spin_gap, occupied.spectral_gap,
                              plus_bott, minus_bott, trs_residual,
                              f"spin-sector Bott index undefined: {reason}")

    # The half-difference removes the opposite charge Chern numbers of the Kramers partners.
    raw_spin_bott = 0.5 * (int(plus_bott.index) - int(minus_bott.index))
    nearest_integer = int(np.rint(raw_spin_bott))
    if abs(raw_spin_bott - nearest_integer) > integer_tolerance:
        return SpinBottResult(None, None, False, spin_gap, occupied.spectral_gap,
                              plus_bott, minus_bott, trs_residual,
                              "spin Bott half-difference is not numerically integral")

    # The Z2 index is the parity of the integer spin Bott index.
    spin_bott_value = nearest_integer
    z2_value = spin_bott_value % 2
    return SpinBottResult(
        spin_bott_value,
        z2_value,
        True,
        spin_gap,
        occupied.spectral_gap,
        plus_bott,
        minus_bott,
        trs_residual,
        None,
    )


def time_reversal_square_residual(n_spinless_sites: int) -> float:
    """Return the residual in U_T U_T* = -I for spin-one-half time reversal."""
    # The antiunitary square is the unitary product U_T U_T* in T=U_T K.
    unitary = time_reversal_unitary(n_spinless_sites)
    # Kramers time reversal must square to minus the identity on every spinful basis state.
    square = unitary @ unitary.conj()
    target = -np.eye(square.shape[0], dtype=_COMPLEX)
    return float(np.linalg.norm(square - target, ord="fro"))


def classify_symmetry(model: SpinfulLatticeModel) -> dict[str, Any]:
    """Classify the model as A or AII from spinful time-reversal symmetry."""
    residual = time_reversal_symmetry_residual(model.hamiltonian_periodic)
    # Spinful time reversal squares to -1, placing a TRS insulator in class AII.
    has_trs = residual <= 1.0e-10
    # The matrix identity checks the Kramers sign rather than merely assuming it.
    square_residual = time_reversal_square_residual(model.n_spinless_sites)
    return {
        "class": "AII" if has_trs else "A",
        "time_reversal_preserved": has_trs,
        "time_reversal_residual": residual,
        "time_reversal_square": -1,
        "time_reversal_square_residual": square_residual,
        "charge_chern_invariant": "forced zero for a gapped TRS insulator" if has_trs else "integer Chern",
        "z2_invariant": "spin Bott, requiring a projected-spin gap" if has_trs else "not applicable",
    }


def build_spinful_honeycomb_model(
    nx: int,
    ny: int,
    *,
    t1: float = 1.0,
    lambda_so: float = 0.0,
    lambda_r: float = 0.0,
    mass: float = 0.0,
    haldane_t2: float = 0.0,
    haldane_phi: float = np.pi / 2.0,
) -> SpinfulLatticeModel:
    """Build the general spinful honeycomb model with optional KM, Rashba and Haldane terms."""
    # The time-reversal properties follow from which spin matrices multiply each hopping term.
    bloch = lambda k1, k2: spinful_honeycomb_bloch(
        k1,
        k2,
        t1=t1,
        lambda_so=lambda_so,
        lambda_r=lambda_r,
        mass=mass,
        haldane_t2=haldane_t2,
        haldane_phi=haldane_phi,
    )
    # A spin-independent Haldane term breaks TRS; intrinsic and Rashba SOC alone preserve it.
    trs_expected = bool(float(haldane_t2) == 0.0)
    return _spinful_fourier_model(
        "Spinful honeycomb",
        nx,
        ny,
        bloch,
        metadata={
            "t1": float(t1),
            "lambda_so": float(lambda_so),
            "lambda_r": float(lambda_r),
            "mass": float(mass),
            "haldane_t2": float(haldane_t2),
            "haldane_phi": float(haldane_phi),
            "time_reversal_expected": trs_expected,
            "symmetry_class": "AII" if trs_expected else "A",
        },
    )


def validate_spinful_bloch_reconstruction(
    model: SpinfulLatticeModel,
    bloch_hamiltonian: Callable[[float, float], ArrayLike],
    momenta: Sequence[tuple[float, float]] | None = None,
) -> float:
    """Compare the full reconstructed 4x4 Bloch matrices against the supplied model."""
    if momenta is None:
        # Generic non-special momenta detect sign and Fourier-phase errors missed by spectra alone.
        momenta = ((0.37, 1.13), (2.1, 0.71), (4.2, 5.4))
    maximum_error = 0.0
    for k1, k2 in momenta:
        # Every displacement is represented by a unique wrapped cell on a mesh of size at least four.
        reconstructed = np.zeros((4, 4), dtype=_COMPLEX)
        source_slice = slice(0, 4)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                destination = (dx % model.nx) * model.ny + (dy % model.ny)
                destination_slice = slice(4 * destination, 4 * destination + 4)
                # The Bloch phase restores the momentum dependence of the cell-to-cell hopping block.
                phase = np.exp(1.0j * (float(k1) * dx + float(k2) * dy))
                reconstructed += model.hamiltonian_periodic[source_slice, destination_slice].toarray() * phase
        # The full matrix comparison detects errors that leave the energy spectrum unchanged.
        expected = np.asarray(bloch_hamiltonian(float(k1), float(k2)), dtype=_COMPLEX)
        maximum_error = max(maximum_error, float(np.linalg.norm(reconstructed - expected, ord="fro")))
    return maximum_error


def spinful_bloch_time_reversal_residual(
    bloch_hamiltonian: Callable[[float, float], ArrayLike],
    momenta: Sequence[tuple[float, float]],
) -> float:
    """Check U_T H(-k)* U_T^dagger = H(k) over an explicit momentum set."""
    # The four-band Bloch basis has two spin states for each of two sublattices.
    unitary = np.kron(
        np.eye(2, dtype=_COMPLEX),
        np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=_COMPLEX),
    )
    maximum_error = 0.0
    for k1, k2 in momenta:
        # Time reversal reverses crystal momentum and complex-conjugates the Bloch matrix.
        at_k = np.asarray(bloch_hamiltonian(float(k1), float(k2)), dtype=_COMPLEX)
        at_minus_k = np.asarray(bloch_hamiltonian(-float(k1), -float(k2)), dtype=_COMPLEX)
        # This residual tests the antiunitary spin-one-half time-reversal relation directly.
        transformed = unitary @ at_minus_k.conj() @ unitary.conj().T
        maximum_error = max(maximum_error, float(np.linalg.norm(transformed - at_k, ord="fro")))
    return maximum_error


def run_stage5_validation() -> dict[str, Any]:
    """Run reproducible Stage 5 acceptance checks and return a JSON-safe report."""
    report: dict[str, Any] = {
        "stage": 5,
        "units": {"hbar": 1, "energy": "eV", "length": "lattice units"},
        "checks": {},
        "symmetry_classes": {
            "A": {
                "symmetry": "No time-reversal symmetry",
                "invariant": "Integer charge Chern number",
                "models": ["spin-selective Haldane", "spin-independent Haldane"],
            },
            "AII": {
                "symmetry": "Spinful time reversal with T^2=-1",
                "invariant": "Z2; spin Bott when the projected-spin gap is open",
                "models": ["Rashba-only", "Kane-Mele"],
            },
        },
        "references": [
            "Kane and Mele, PRL 95, 226801 (2005), DOI:10.1103/PhysRevLett.95.226801",
            "Kane and Mele, PRL 95, 146802 (2005), DOI:10.1103/PhysRevLett.95.146802",
            "Huang and Liu, PRB 98, 125130 (2018), DOI:10.1103/PhysRevB.98.125130",
            "Huang and Liu, PRL 121, 126401 (2018), DOI:10.1103/PhysRevLett.121.126401",
        ],
    }

    # T11: sweep Rashba strength while keeping all time-reversal-breaking terms zero.
    rashba_rows = []
    for lambda_r in (0.0, 0.05, 0.2, 0.7, 1.5, 2.0):
        # A Semenoff mass opens a bulk gap without breaking time reversal; SOC remains Rashba-only.
        gapped_model = build_rashba_only_model(6, 6, lambda_r, mass=0.5)
        audit = audit_time_reversal_charge_chern(gapped_model)
        if not audit.defined:
            raise AssertionError(f"gapped Rashba-only model unexpectedly undefined at lambda_R={lambda_r}")
        # Time reversal forbids a nonzero charge Chern number in every gapped test case.
        if audit.chern != 0:
            raise AssertionError(f"BUG: Rashba-only charge Chern is {audit.chern} at lambda_R={lambda_r}")
        rashba_rows.append({
            "lambda_r_eV": lambda_r,
            "chern": audit.chern,
            "defined": audit.defined,
            "spectral_gap_eV": audit.spectral_gap,
            "time_reversal_residual": audit.time_reversal_residual,
        })

    # The massless pure-Rashba honeycomb model is checked separately because its Dirac spectrum is gapless.
    gapless_rashba = build_rashba_only_model(6, 6, 0.2, mass=0.0)
    gapless_audit = audit_time_reversal_charge_chern(gapless_rashba)
    if gapless_audit.chern != 0 or gapless_audit.defined:
        raise AssertionError("gapless Rashba-only model must report symmetry-forced zero but undefined invariant")
    report["checks"]["T11_rashba_only"] = {
        "status": "PASS",
        "gapped_sweep": rashba_rows,
        "gapless_zero_mass_case": gapless_audit.to_dict(),
    }

    # T12: intrinsic Kane-Mele SOC opens a bulk gap and produces a nontrivial spin Bott parity.
    kane_mele = build_kane_mele_model(6, 6, lambda_so=0.06, lambda_r=0.0, mass=0.0)
    km_occupied = occupied_subspace(kane_mele.hamiltonian_periodic, 0.0)
    km_spin_bott = spin_bott_z2(kane_mele)
    if km_occupied.spectral_gap <= 0.0:
        raise AssertionError("Kane-Mele intrinsic SOC did not open a bulk gap")
    if not km_spin_bott.defined or km_spin_bott.z2 != 1:
        raise AssertionError(f"Kane-Mele spin Bott did not return nontrivial Z2: {km_spin_bott.reason}")
    if km_spin_bott.plus_bott.index != -km_spin_bott.minus_bott.index:
        raise AssertionError("time-reversed Kane-Mele spin sectors do not have opposite Bott indices")

    # A weak Rashba term tests spin mixing while keeping time reversal and the projected-spin gap open.
    kane_mele_rashba = build_kane_mele_model(6, 6, lambda_so=0.06, lambda_r=0.05, mass=0.0)
    kmr_result = spin_bott_z2(kane_mele_rashba)
    if not kmr_result.defined or kmr_result.z2 != 1:
        raise AssertionError(f"Kane-Mele phase failed under weak Rashba mixing: {kmr_result.reason}")
    report["checks"]["T12_kane_mele"] = {
        "status": "PASS",
        "formulation": "Huang-Liu spin Bott index: Bs=(B_plus-B_minus)/2; Z2=Bs mod 2",
        "intrinsic_only": {
            "spectral_gap_eV": km_occupied.spectral_gap,
            "spin_gap": km_spin_bott.spin_gap,
            "spin_bott": km_spin_bott.spin_bott,
            "z2": km_spin_bott.z2,
            "plus_bott": km_spin_bott.plus_bott.index,
            "minus_bott": km_spin_bott.minus_bott.index,
            "time_reversal_residual": km_spin_bott.time_reversal_residual,
        },
        "with_weak_rashba": {
            "spectral_gap_eV": kmr_result.charge_gap,
            "spin_gap": kmr_result.spin_gap,
            "spin_bott": kmr_result.spin_bott,
            "z2": kmr_result.z2,
            "time_reversal_residual": kmr_result.time_reversal_residual,
        },
    }

    # T13: the spin-selective Haldane model has one active Chern-carrying spin sector.
    critical_mass = float(3.0 * np.sqrt(3.0) * abs(0.15 * math.sin(np.pi / 2.0)))
    haldane_rows = []
    for t2 in (0.15, -0.15):
        for boundary_factor in (0.99, 1.01):
            mass = boundary_factor * critical_mass
            model = build_spin_selective_haldane_model(
                6, 6, t1=1.0, t2=t2, phi=np.pi / 2.0, mass=mass, spectator_energy=5.0
            )
            occupied = occupied_subspace(model.hamiltonian_periodic, 0.0)
            # Bott is the charge Chern index on the periodic finite torus.
            result = bott_index(
                model.hamiltonian_periodic,
                model.fractional_coordinates,
                model.nx,
                model.ny,
                0.0,
            )
            expected = int(np.sign(t2)) if abs(mass) < critical_mass else 0
            if not result.defined or result.index != expected:
                raise AssertionError(
                    f"Haldane Chern mismatch for t2={t2}, M={mass}: {result.index}, expected {expected}"
                )
            if occupied.occupied_count != model.n_cells:
                raise AssertionError("spin-selective Haldane filling differs from one active valence band per cell")
            haldane_rows.append({
                "t2_eV": t2,
                "mass_eV": mass,
                "boundary_factor": boundary_factor,
                "critical_mass_eV": critical_mass,
                "spectral_gap_eV": occupied.spectral_gap,
                "chern": result.index,
                "expected_chern": expected,
                "time_reversal_residual": time_reversal_symmetry_residual(model.hamiltonian_periodic),
            })
    # A spin-degenerate Haldane term is also tested: two identical active spins add their Chern numbers.
    spin_degenerate_rows = []
    for t2 in (0.15, -0.15):
        model = build_spinful_honeycomb_model(
            6, 6, lambda_so=0.0, lambda_r=0.0, mass=0.2, haldane_t2=t2
        )
        result = bott_index(
            model.hamiltonian_periodic,
            model.fractional_coordinates,
            model.nx,
            model.ny,
            0.0,
        )
        expected = 2 * int(np.sign(t2))
        if not result.defined or result.index != expected:
            raise AssertionError("spin-degenerate Haldane benchmark did not give two equal-spin Chern copies")
        spin_degenerate_rows.append({"t2_eV": t2, "chern_total": result.index, "chern_per_spin": int(np.sign(t2))})

    report["checks"]["T13_trs_breaking_haldane"] = {
        "status": "PASS",
        "model_note": (
            "The acceptance test uses one active spin Haldane block plus an empty positive-energy "
            "spin spectator, giving total Chern +/-1. A conventional spin-degenerate Haldane term "
            "has two occupied spin copies and gives total Chern +/-2, as tested separately."
        ),
        "critical_mass_eV": critical_mass,
        "spin_selective_sweep_total_chern_pm1": haldane_rows,
        "spin_degenerate_reference_total_chern_pm2": spin_degenerate_rows,
    }

    # Every constructed model must reconstruct its four-band Bloch matrix, not merely its eigenvalues.
    reconstruction_model = build_kane_mele_model(6, 6, lambda_so=0.06, lambda_r=0.05)
    reconstruction_error = validate_spinful_bloch_reconstruction(
        reconstruction_model,
        lambda k1, k2: spinful_honeycomb_bloch(
            k1, k2, lambda_so=0.06, lambda_r=0.05
        ),
    )
    if reconstruction_error > 1.0e-10:
        raise AssertionError(f"spinful full Bloch reconstruction error is too large: {reconstruction_error:.3e}")
    bloch_trs_error = spinful_bloch_time_reversal_residual(
        lambda k1, k2: spinful_honeycomb_bloch(k1, k2, lambda_so=0.06, lambda_r=0.05),
        ((0.31, 1.11), (2.13, 0.72), (4.71, 5.13)),
    )
    if bloch_trs_error > 1.0e-10:
        raise AssertionError(f"spinful Bloch time-reversal residual is too large: {bloch_trs_error:.3e}")
    # The classification table is tied to measured real-space symmetry residuals.
    symmetry_models = {
        "Kane-Mele": classify_symmetry(kane_mele),
        "Rashba-only": classify_symmetry(build_rashba_only_model(6, 6, 0.2, mass=0.5)),
        "spin-selective Haldane": classify_symmetry(
            build_spin_selective_haldane_model(6, 6, t2=0.15, mass=0.2)
        ),
    }
    report["checks"]["model_integrity"] = {
        "status": "PASS",
        "full_bloch_reconstruction_error": reconstruction_error,
        "bloch_time_reversal_residual": bloch_trs_error,
        "time_reversal_square_residual": time_reversal_square_residual(kane_mele.n_spinless_sites),
        "symmetry_models": symmetry_models,
        "dimension_rule": "n_spinful_basis = 2 * n_spinless_basis",
    }

    report["status"] = "PASS"
    return report
