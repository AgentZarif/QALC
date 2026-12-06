"""QALC Stages 2-3: sparse tight-binding construction and unitary propagation.

Units follow the QALC convention established in ``qalc_core.py``: hbar = 1,
energies are measured in eV, coordinates are measured in lattice units, and
no implicit unit conversions are performed.

This module builds finite tight-binding matrices from explicit site coordinates
and advances time-independent systems with a sparse Cayley propagator. Open
boundaries are used by default. Periodic images are included only when
``periodic_lengths`` is supplied. Topological diagnostics belong to Stage 4.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import norm as sparse_norm, splu, eigsh, expm_multiply
import sympy as sp

from qalc_core import QuantumSolver, QuantumState


_COMPLEX = np.complex128
_FLOAT = np.float64


@dataclass(frozen=True)
class TightBindingSystem:
    """A finite tight-binding Hamiltonian and its real-space position operators.

    ``H`` is an N by N sparse Hermitian matrix. ``X`` and ``Y`` are sparse
    diagonal matrices containing the first and second coordinate components;
    for a one-dimensional geometry ``Y`` is the zero operator.
    """

    coordinates: NDArray[np.float64]
    onsite_energies: NDArray[np.float64]
    H: csr_matrix
    X: csr_matrix
    Y: csr_matrix

    @property
    def n_sites(self) -> int:
        """Number of tight-binding sites represented by the basis."""
        return int(self.coordinates.shape[0])

    @property
    def dimension(self) -> int:
        """Spatial coordinate dimension supplied by the caller."""
        return int(self.coordinates.shape[1])


def _as_coordinates(coordinates: ArrayLike) -> NDArray[np.float64]:
    """Validate and normalize coordinates to an N by d real array."""
    raw = np.asarray(coordinates)
    if np.iscomplexobj(raw):
        # Spatial coordinates must be real-valued, unlike wavefunction amplitudes.
        if not bool(np.all(np.imag(raw) == 0.0)):
            raise ValueError("coordinates must be real-valued")
        raw = np.real(raw)
    positions = np.asarray(raw, dtype=_FLOAT)
    if positions.ndim == 1:
        # A flat coordinate list represents N sites on a one-dimensional line.
        positions = positions[:, np.newaxis]
    if positions.ndim != 2 or positions.shape[0] == 0 or positions.shape[1] == 0:
        raise ValueError("coordinates must have shape (n_sites, spatial_dimension)")
    if not bool(np.all(np.isfinite(positions))):
        raise ValueError("coordinates must contain only finite values")
    return np.array(positions, dtype=_FLOAT, copy=True)


def _as_onsite_energies(onsite: ArrayLike | float, n_sites: int) -> NDArray[np.float64]:
    """Expand a scalar on-site energy or validate one real energy per site."""
    raw = np.asarray(onsite)
    if np.iscomplexobj(raw):
        # A diagonal on-site term is Hermitian only when each site energy is real.
        if not bool(np.all(np.imag(raw) == 0.0)):
            raise ValueError("onsite energies must be real for a Hermitian Hamiltonian")
        raw = np.real(raw)
    values = np.asarray(raw, dtype=_FLOAT)
    if values.ndim == 0:
        # The same scalar site energy is assigned to every basis site.
        values = np.full(n_sites, float(values), dtype=_FLOAT)
    if values.ndim != 1 or values.size != n_sites:
        raise ValueError("onsite must be a scalar or a vector with one value per site")
    if not bool(np.all(np.isfinite(values))):
        raise ValueError("onsite energies must be finite")
    return np.array(values, dtype=_FLOAT, copy=True)


def _as_periodic_lengths(
    periodic_lengths: Sequence[float] | ArrayLike | None,
    spatial_dimension: int,
) -> NDArray[np.float64] | None:
    """Validate positive box lengths for periodic dimensions, when requested."""
    if periodic_lengths is None:
        return None
    lengths = np.asarray(periodic_lengths, dtype=_FLOAT)
    if lengths.ndim == 0 and spatial_dimension == 1:
        # A scalar box length is unambiguous for a one-dimensional system.
        lengths = lengths.reshape(1)
    if lengths.ndim != 1 or lengths.size != spatial_dimension:
        raise ValueError("periodic_lengths must have one positive value per dimension")
    if not bool(np.all(np.isfinite(lengths))) or not bool(np.all(lengths > 0.0)):
        raise ValueError("periodic_lengths must contain finite, strictly positive values")
    return lengths


def _canonical_bond(
    site_i: int,
    site_j: int,
    image_shift: tuple[int, ...],
) -> tuple[int, int, tuple[int, ...]]:
    """Give a bond and its reverse the same key, retaining distinct images."""
    # Reversing a periodic bond exchanges its endpoints and negates its image shift.
    forward = (site_i, site_j, image_shift)
    reverse = (site_j, site_i, tuple(-component for component in image_shift))
    return min(forward, reverse)


def build_tight_binding_hamiltonian(
    coordinates: ArrayLike,
    neighbor_cutoff: float,
    hopping: complex,
    onsite: ArrayLike | float = 0.0,
    *,
    periodic_lengths: Sequence[float] | ArrayLike | None = None,
) -> csr_matrix:
    """Construct a sparse Hermitian nearest-neighbor tight-binding matrix.

    The matrix convention is ``H_ij = -t`` for each directed geometric bond,
    with the reverse matrix element set to ``-conjugate(t)``.  Multiple physical
    bonds that connect the same pair of basis sites are accumulated, not
    overwritten.  On-site energies form the diagonal.

    Args:
        coordinates: Site positions with shape ``(N, d)``; a flat array means
            N one-dimensional positions.
        neighbor_cutoff: Positive distance at which a geometric bond is included.
        hopping: Finite scalar hopping amplitude; complex values are supported.
        onsite: One real on-site energy or one real value per site.
        periodic_lengths: Optional positive length per spatial dimension.  When
            omitted the cluster has open boundaries.  When provided, periodic
            images within the cutoff are included.

    Returns:
        An N by N complex128 CSR matrix. Duplicate COO entries are explicitly
        summed before the matrix is returned.

    Raises:
        ValueError: If the geometry or physical parameters are invalid.
        AssertionError: If the assembled matrix fails the Hermiticity contract.
    """
    positions = _as_coordinates(coordinates)
    n_sites, spatial_dimension = positions.shape

    # A geometric neighbor cutoff must be finite and strictly positive.
    cutoff = float(neighbor_cutoff)
    if not math.isfinite(cutoff) or cutoff <= 0.0:
        raise ValueError("neighbor_cutoff must be finite and strictly positive")

    # Hopping may carry a phase, but its real and imaginary parts must be finite.
    hopping_value = complex(hopping)
    if not (math.isfinite(hopping_value.real) and math.isfinite(hopping_value.imag)):
        raise ValueError("hopping must be finite")

    site_energies = _as_onsite_energies(onsite, n_sites)
    box_lengths = _as_periodic_lengths(periodic_lengths, spatial_dimension)

    # COO triplets preserve repeated physical bonds until they can be summed correctly.
    rows: list[int] = []
    columns: list[int] = []
    data: list[complex] = []

    # Each site's on-site energy contributes to its own diagonal matrix element.
    for site_index, site_energy in enumerate(site_energies):
        if site_energy != 0.0:
            rows.append(site_index)
            columns.append(site_index)
            data.append(complex(site_energy))

    if box_lengths is None:
        # No image translations are available for an open finite cluster.
        image_shifts = [(0,) * spatial_dimension]
        geometry_scale = max(cutoff, float(np.max(np.abs(positions))))
    else:
        # Include enough neighboring copies to cover every image within the cutoff.
        image_ranges = [
            range(-int(math.ceil(cutoff / length)) - 1,
                  int(math.ceil(cutoff / length)) + 2)
            for length in box_lengths
        ]
        image_shifts = list(product(*image_ranges))
        # The coordinate and box magnitudes set the scale of roundoff in image displacements.
        geometry_scale = max(
            cutoff,
            float(np.max(np.abs(positions))),
            float(np.max(box_lengths)),
        )

    # Floating-point subtraction and image translation can move an exact boundary bond by a few ulps.
    roundoff_guard = (
        np.finfo(_FLOAT).eps
        * geometry_scale
        * float(4 + 2 * spatial_dimension)
    )
    # This guard follows machine precision and geometry scale; it is not a physical range parameter.
    inclusive_cutoff = cutoff + roundoff_guard

    # A zero hopping amplitude contributes no off-diagonal or image-bond terms.
    if hopping_value != 0.0:
        # Enumerate ordered site pairs and periodic images; canonical keys remove reverse duplicates.
        for site_i in range(n_sites):
            for site_j in range(n_sites):
                for image_shift in image_shifts:
                    shift_tuple = tuple(int(component) for component in image_shift)
                    # The unshifted copy of a site is not a hopping bond to itself.
                    if site_i == site_j and not any(shift_tuple):
                        continue

                    # Translate the destination site into the selected periodic image.
                    displacement = positions[site_j] - positions[site_i]
                    if box_lengths is not None:
                        displacement = displacement + np.asarray(shift_tuple) * box_lengths
                    # Euclidean distance determines whether this pair lies within the cutoff.
                    distance = float(np.linalg.norm(displacement))
                    if distance > inclusive_cutoff:
                        continue

                    # A bond and its reverse describe one physical connection, not two.
                    bond_key = _canonical_bond(site_i, site_j, shift_tuple)
                    if bond_key != (site_i, site_j, shift_tuple):
                        continue
                    source, destination, _ = bond_key

                    # The forward hopping contributes -t to H[source, destination].
                    rows.append(source)
                    columns.append(destination)
                    data.append(-hopping_value)

                    # Hermiticity requires the reverse hopping to be the complex conjugate.
                    rows.append(destination)
                    columns.append(source)
                    data.append(-np.conjugate(hopping_value))

    # COO construction retains duplicate (row, column) pairs from distinct periodic bonds.
    hamiltonian_coo = sparse.coo_matrix(
        (np.asarray(data, dtype=_COMPLEX), (rows, columns)),
        shape=(n_sites, n_sites),
        dtype=_COMPLEX,
    )
    # Summing duplicates is essential: periodic images can connect the same two sites.
    hamiltonian_coo.sum_duplicates()
    hamiltonian = hamiltonian_coo.tocsr()
    # CSR conversion is followed by an explicit duplicate consolidation for a stable contract.
    hamiltonian.sum_duplicates()

    # The Frobenius norm measures the full sparse-matrix difference from its adjoint.
    hermiticity_error = float(sparse_norm(hamiltonian - hamiltonian.getH(), ord="fro"))
    # The Stage 2 acceptance contract requires this absolute error to be below 1e-14.
    assert hermiticity_error < 1.0e-14, (
        "Hamiltonian is not Hermitian: "
        f"||H - H^dagger||_F = {hermiticity_error:.17g}"
    )

    return hamiltonian


def build_position_operators(coordinates: ArrayLike) -> tuple[csr_matrix, csr_matrix]:
    """Build sparse diagonal X and Y position operators from site coordinates."""
    positions = _as_coordinates(coordinates)

    # The first coordinate of each site is the eigenvalue of the X position operator.
    x_operator = sparse.diags(positions[:, 0], offsets=0, format="csr", dtype=_FLOAT)
    if positions.shape[1] >= 2:
        # In two or more dimensions, the second coordinate supplies the Y eigenvalues.
        y_values = positions[:, 1]
    else:
        # A one-dimensional geometry has no transverse coordinate, so Y is identically zero.
        y_values = np.zeros(positions.shape[0], dtype=_FLOAT)
    # Position operators are diagonal because each site basis state is localized at one coordinate.
    y_operator = sparse.diags(y_values, offsets=0, format="csr", dtype=_FLOAT)
    return x_operator, y_operator


def build_tight_binding_system(
    coordinates: ArrayLike,
    neighbor_cutoff: float,
    hopping: complex,
    onsite: ArrayLike | float = 0.0,
    *,
    periodic_lengths: Sequence[float] | ArrayLike | None = None,
) -> TightBindingSystem:
    """Build the Hamiltonian and real-space position operators together."""
    positions = _as_coordinates(coordinates)
    site_energies = _as_onsite_energies(onsite, positions.shape[0])

    # The Hamiltonian builder receives validated positions and physical parameters.
    hamiltonian = build_tight_binding_hamiltonian(
        positions,
        neighbor_cutoff,
        hopping,
        site_energies,
        periodic_lengths=periodic_lengths,
    )
    # X and Y act diagonally in the localized site basis.
    x_operator, y_operator = build_position_operators(positions)

    # Frozen metadata arrays prevent accidental coordinate or onsite mutation after construction.
    positions.setflags(write=False)
    site_energies.setflags(write=False)
    return TightBindingSystem(
        coordinates=positions,
        onsite_energies=site_energies,
        H=hamiltonian,
        X=x_operator,
        Y=y_operator,
    )


def periodic_chain_system(
    n_sites: int,
    hopping: float,
    lattice_spacing: float = 1.0,
    onsite: ArrayLike | float = 0.0,
) -> TightBindingSystem:
    """Convenience constructor for a one-dimensional periodic nearest-neighbor ring."""
    if isinstance(n_sites, bool) or not isinstance(n_sites, (int, np.integer)) or n_sites < 1:
        raise ValueError("n_sites must be a positive integer")

    # The lattice spacing fixes both the coordinate separation and the neighbor cutoff.
    spacing = float(lattice_spacing)
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("lattice_spacing must be finite and strictly positive")

    # Equally spaced sites occupy one periodic cell of total length N times the spacing.
    coordinates = np.arange(int(n_sites), dtype=_FLOAT) * spacing
    periodic_length = float(n_sites) * spacing
    return build_tight_binding_system(
        coordinates,
        neighbor_cutoff=spacing,
        hopping=hopping,
        onsite=onsite,
        periodic_lengths=[periodic_length],
    )


def periodic_chain_reference_spectrum(
    n_sites: int,
    hopping: float,
    lattice_spacing: float = 1.0,
    onsite: float = 0.0,
) -> NDArray[np.float64]:
    """Return the closed-form periodic-chain energies sorted in ascending order.

    For a one-orbital chain with real nearest-neighbor hopping, the dispersion is
    ``E(k) = onsite - 2*t*cos(k*a)`` and the allowed momenta are ``k = 2*pi*n/(N*a)``.
    This function is a mathematical reference for validation, not a numerical solver.
    """
    if isinstance(n_sites, bool) or not isinstance(n_sites, (int, np.integer)) or n_sites < 1:
        raise ValueError("n_sites must be a positive integer")
    spacing = float(lattice_spacing)
    hopping_value = float(hopping)
    onsite_value = float(onsite)
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("lattice_spacing must be finite and strictly positive")
    if not math.isfinite(hopping_value) or not math.isfinite(onsite_value):
        raise ValueError("hopping and onsite must be finite real values")

    # Integer mode labels enumerate the N allowed wave numbers in the periodic cell.
    mode_indices = np.arange(int(n_sites), dtype=_FLOAT)
    # Periodicity quantizes momentum in steps of 2*pi divided by the ring circumference.
    wave_numbers = 2.0 * np.pi * mode_indices / (float(n_sites) * spacing)
    # The nearest-neighbor tight-binding dispersion is onsite minus 2*t*cos(k*a).
    energies = onsite_value - 2.0 * hopping_value * np.cos(wave_numbers * spacing)
    # Sorting removes dependence on the order in which momentum modes were enumerated.
    return np.sort(np.asarray(energies, dtype=_FLOAT))


class CayleyTightBindingSolver(QuantumSolver):
    """Time-independent sparse tight-binding solver using Cayley propagation.

    The reduced Planck constant is one, energies are in eV, and times use the
    reciprocal-energy unit implied by that convention.  The solver accepts a
    finite Hermitian Hamiltonian and a normalized initial wavefunction.

    For a fixed timestep, the left Cayley matrix is factorized once with
    ``splu`` and reused.  A different timestep changes that matrix and therefore
    requires a new factorization.  The method is unconditionally norm-preserving
    in exact arithmetic for Hermitian H, although its phase error grows for large
    timesteps.
    """

    def __init__(
        self,
        hamiltonian: sparse.spmatrix | np.ndarray,
        psi0: ArrayLike,
        *,
        x_operator: sparse.spmatrix | np.ndarray | None = None,
        y_operator: sparse.spmatrix | np.ndarray | None = None,
        hermiticity_tolerance: float = 1.0e-14,
        normalization_tolerance: float = 1.0e-10,
    ) -> None:
        # Copying the input matrix prevents later caller mutation from changing the model.
        matrix = sparse.csr_matrix(hamiltonian, dtype=_COMPLEX, copy=True)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("hamiltonian must be a non-empty square matrix")
        # Sparse entries must be finite before any factorization is attempted.
        if not bool(np.all(np.isfinite(matrix.data))):
            raise ValueError("hamiltonian must contain only finite values")
        # The Hermiticity check ensures the Cayley transform has the unitary property used here.
        hermiticity_error = float(sparse_norm(matrix - matrix.getH(), ord="fro"))
        if not math.isfinite(hermiticity_tolerance) or hermiticity_tolerance < 0.0:
            raise ValueError("hermiticity_tolerance must be finite and non-negative")
        if hermiticity_error >= float(hermiticity_tolerance) and hermiticity_error != 0.0:
            raise ValueError(
                "hamiltonian is not Hermitian within tolerance: "
                f"error={hermiticity_error:.17g}, tolerance={hermiticity_tolerance:.17g}"
            )

        # The initial wavefunction is represented by one complex amplitude per basis site.
        initial_vector = np.asarray(psi0, dtype=_COMPLEX).copy()
        if initial_vector.ndim != 1 or initial_vector.size != matrix.shape[0]:
            raise ValueError("psi0 must be a vector matching the Hamiltonian dimension")
        if not bool(np.all(np.isfinite(initial_vector))):
            raise ValueError("psi0 must contain only finite values")
        # Quantum probability is the squared magnitude of the supplied wavefunction.
        initial_norm = float(np.real(np.vdot(initial_vector, initial_vector)))
        if not math.isfinite(normalization_tolerance) or normalization_tolerance < 0.0:
            raise ValueError("normalization_tolerance must be finite and non-negative")
        if abs(initial_norm - 1.0) > float(normalization_tolerance):
            raise ValueError(
                "psi0 must already be normalized; QALC will not silently renormalize it "
                f"(measured norm={initial_norm:.17g})"
            )

        # Position operators are optional at this stage and must match the site basis.
        self._x_operator = self._validate_position_operator(x_operator, matrix.shape[0], "x_operator")
        self._y_operator = self._validate_position_operator(y_operator, matrix.shape[0], "y_operator")
        self._hamiltonian = matrix
        self._hamiltonian.sum_duplicates()
        self._psi0 = initial_vector
        self._psi0.setflags(write=False)
        self._time = 0.0
        self._psi = initial_vector.copy()
        self._factorization = None
        self._right_matrix: csr_matrix | None = None
        self._factorization_dt: float | None = None
        self._factorization_count = 0
        self._state = self._make_state(self._psi, self._time)
        self._spectral_norm_cache: float | None = None

    @staticmethod
    def _validate_position_operator(
        operator: sparse.spmatrix | np.ndarray | None,
        dimension: int,
        name: str,
    ) -> csr_matrix | None:
        """Copy and validate an optional square position operator."""
        if operator is None:
            return None
        # Position operators act in the same basis as the wavefunction.
        result = sparse.csr_matrix(operator, dtype=_COMPLEX, copy=True)
        if result.shape != (dimension, dimension):
            raise ValueError(f"{name} must match the Hamiltonian dimensions")
        if not bool(np.all(np.isfinite(result.data))):
            raise ValueError(f"{name} must contain only finite values")
        # Real-space coordinates are represented by Hermitian diagonal operators.
        position_hermiticity_error = float(sparse_norm(result - result.getH(), ord="fro"))
        if position_hermiticity_error >= 1.0e-14 and position_hermiticity_error != 0.0:
            raise ValueError(f"{name} must be Hermitian")
        return result

    @property
    def hamiltonian(self) -> csr_matrix:
        """Return a copy of the fixed sparse Hamiltonian."""
        return self._hamiltonian.copy()

    @property
    def factorization_count(self) -> int:
        """Number of sparse LU factorizations performed by this solver."""
        return int(self._factorization_count)

    @property
    def factorization_dt(self) -> float | None:
        """Timestep associated with the currently cached Cayley factorization."""
        return self._factorization_dt

    def _make_state(self, vector: np.ndarray, time_value: float) -> QuantumState:
        # Applying H gives the energy-weighted wavefunction needed for expectation values.
        h_psi = self._hamiltonian @ vector
        # The norm is the total probability carried by the state.
        norm_value = float(np.real(np.vdot(vector, vector)))
        # The expected energy is the wavefunction's Hamiltonian expectation value.
        energy_value = float(np.real(np.vdot(vector, h_psi)))
        # The energy variance is the squared size of (H - mean energy) acting on the state.
        centered_energy_state = h_psi - energy_value * vector
        energy_variance = float(np.real(np.vdot(centered_energy_state, centered_energy_state)))
        return QuantumState(
            time=time_value,
            psi=vector,
            norm=norm_value,
            energy=energy_value,
            energy_variance=energy_variance,
            is_stable=True,
            metadata={
                "solver": "CayleyTightBindingSolver",
                "integrator": "Cayley-Crank-Nicolson",
                "hamiltonian_time_independent": True,
                "factorization_count": self._factorization_count,
            },
        )

    def _factorize_for_timestep(self, dt: float) -> None:
        """Build and cache the left Cayley matrix factorization for one dt."""
        # The identity acts as the neutral operator on every wavefunction component.
        identity = sparse.identity(self._hamiltonian.shape[0], dtype=_COMPLEX, format="csc")
        # The left Cayley matrix adds the positive imaginary half-step Hamiltonian.
        left_matrix = identity + (0.5j * dt) * self._hamiltonian.tocsc()
        # The right Cayley matrix uses the corresponding negative imaginary half-step.
        self._right_matrix = (
            sparse.identity(self._hamiltonian.shape[0], dtype=_COMPLEX, format="csr")
            - (0.5j * dt) * self._hamiltonian
        )
        # Sparse LU is computed once and reused while the timestep remains unchanged.
        self._factorization = splu(left_matrix.tocsc())
        self._factorization_dt = dt
        self._factorization_count += 1

    def step(self, dt: float) -> None:
        """Advance one step with the unitary Cayley transform."""
        interval = float(dt)
        if not math.isfinite(interval):
            raise ValueError("dt must be finite")
        # A timestep change alters both Cayley matrices, so discard the old factorization.
        if self._factorization is None or self._factorization_dt != interval:
            self._factorize_for_timestep(interval)
        # The Cayley transform of a Hermitian Hamiltonian is unitary, so it preserves norm.
        right_hand_side = self._right_matrix @ self._psi
        # Solving the cached left system completes (I + iHdt/2)^-1(I - iHdt/2) psi.
        next_vector = self._factorization.solve(np.asarray(right_hand_side, dtype=_COMPLEX))
        # Reject arithmetic overflow at the solver boundary instead of storing corrupt state.
        if not bool(np.all(np.isfinite(next_vector))):
            raise FloatingPointError("Cayley propagation produced a non-finite wavefunction")
        # Time advances by the exact interval supplied for this discrete step.
        next_time = self._time + interval
        self._psi = np.asarray(next_vector, dtype=_COMPLEX)
        self._time = float(next_time)
        self._state = self._make_state(self._psi, self._time)

    def get_state(self) -> QuantumState:
        """Return a detached immutable snapshot of the current state."""
        return QuantumState(
            time=self._state.time,
            psi=self._state.psi,
            norm=self._state.norm,
            energy=self._state.energy,
            energy_variance=self._state.energy_variance,
            is_stable=self._state.is_stable,
            metadata=self._state.metadata,
        )

    def get_symbolic_laws(self) -> dict[str, sp.Expr]:
        """Return the norm and energy conservation laws for the core verifier."""
        norm_symbol = sp.Symbol("norm", real=True)
        energy_symbol = sp.Symbol("energy", real=True)
        initial_energy_symbol = sp.Symbol("energy_0", real=True)
        # Probability conservation requires the state norm to remain one.
        norm_law = norm_symbol - sp.Integer(1)
        # A time-independent Hamiltonian conserves the expected energy.
        energy_law = energy_symbol - initial_energy_symbol
        return {
            "norm_conservation": norm_law,
            "energy_conservation": energy_law,
        }

    def _spectral_norm(self) -> float:
        """Compute the spectral norm of the Hermitian Hamiltonian once."""
        if self._spectral_norm_cache is not None:
            return self._spectral_norm_cache
        # For one- and two-site matrices, a dense singular-value norm is robust and exact enough.
        dimension = self._hamiltonian.shape[0]
        if dimension <= 2:
            value = float(np.linalg.norm(self._hamiltonian.toarray(), ord=2))
        else:
            # The extreme algebraic eigenvalues determine the norm of a Hermitian matrix.
            largest = float(eigsh(self._hamiltonian, k=1, which="LA", return_eigenvectors=False)[0])
            smallest = float(eigsh(self._hamiltonian, k=1, which="SA", return_eigenvectors=False)[0])
            value = max(abs(largest), abs(smallest))
        self._spectral_norm_cache = value
        return value

    def stability_dt(self) -> float:
        """Return the inverse spectral norm as a characteristic time scale."""
        # The inverse largest energy scale is the characteristic time associated with H.
        h_norm = self._spectral_norm()
        if h_norm == 0.0:
            return math.inf
        return 1.0 / h_norm

    def occupied_projector(self, E_F: float) -> np.ndarray:
        """Return the finite-system projector onto eigenstates below the Fermi energy."""
        fermi_energy = float(E_F)
        if not math.isfinite(fermi_energy):
            raise ValueError("E_F must be finite")
        # Dense diagonalization gives orthonormal energy eigenvectors for this finite basis.
        eigenvalues, eigenvectors = np.linalg.eigh(self._hamiltonian.toarray())
        # Occupied columns span exactly those energy eigenstates strictly below E_F.
        occupied_vectors = eigenvectors[:, eigenvalues < fermi_energy]
        # The projector is the sum of outer products of the occupied eigenvectors.
        return np.asarray(occupied_vectors @ occupied_vectors.conj().T, dtype=_COMPLEX)

    def topology(self) -> dict[str, Any]:
        """Report topology as unavailable until the Stage 4 diagnostics are implemented."""
        if self._x_operator is None or self._y_operator is None:
            return {
                "status": "UNDEFINED",
                "reason": "Position operators were not supplied; real-space topology is unavailable.",
            }
        return {
            "status": "NOT_IMPLEMENTED",
            "reason": "Bott, local Chern, and spectral-localizer diagnostics belong to Stage 4.",
        }

    def analytic_reference(self) -> Callable[[float], np.ndarray]:
        """Return a matrix-exponential reference action for validation."""
        def reference(requested_time: float) -> np.ndarray:
            time_value = float(requested_time)
            if not math.isfinite(time_value):
                raise ValueError("reference time must be finite")
            # The exact time-independent Schrödinger solution applies exp(-iHt) to psi(0).
            evolved = expm_multiply((-1j * time_value) * self._hamiltonian, self._psi0)
            return np.asarray(evolved, dtype=_COMPLEX)

        return reference


__all__ = [
    "TightBindingSystem",
    "CayleyTightBindingSolver",
    "build_position_operators",
    "build_tight_binding_hamiltonian",
    "build_tight_binding_system",
    "periodic_chain_reference_spectrum",
    "periodic_chain_system",
]
