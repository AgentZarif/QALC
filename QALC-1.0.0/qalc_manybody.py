"""Small, symmetry-resolved exact diagonalization for spin-1/2 chains.

This module is deliberately separate from qalc_basis.SiteBasis: SiteBasis is a
single-particle site/orbital basis, whereas SpinSectorBasis represents a
tensor-product spin Hilbert space restricted to a fixed total S^z sector.
"""

from __future__ import annotations

from itertools import combinations
import math
from numbers import Real
from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse

from qalc_hamiltonian import EigenResult, Hamiltonian, HamiltonianError


class ManyBodyError(ValueError):
    """Raised when a many-body model or symmetry sector is invalid."""


def _integer(value: Any, label: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ManyBodyError(f"{label} must be an integer")
    result = int(value)
    if result < minimum:
        raise ManyBodyError(f"{label} must be at least {minimum}")
    return result


def _finite_real(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ManyBodyError(f"{label} must be a real number, not a boolean")
    result = float(value)
    if not math.isfinite(result):
        raise ManyBodyError(f"{label} must be finite")
    return result


def spin_sector_dimension(n_sites: int, n_up: int) -> int:
    """Return C(n_sites, n_up), the fixed-Sz spin-1/2 sector dimension."""
    sites = _integer(n_sites, "n_sites")
    up = _integer(n_up, "n_up", minimum=0)
    if up > sites:
        raise ManyBodyError("n_up cannot exceed n_sites")
    return math.comb(sites, up)


def hubbard_sector_dimension(n_sites: int, n_up: int, n_down: int) -> int:
    """Return C(N,n_up) C(N,n_down) for a fixed-population Hubbard sector.

    This is a dimension estimator only. QALC does not yet implement a
    Hubbard-model Hamiltonian or fermionic operator algebra in this module.
    """
    sites = _integer(n_sites, "n_sites")
    up = _integer(n_up, "n_up", minimum=0)
    down = _integer(n_down, "n_down", minimum=0)
    if up > sites or down > sites:
        raise ManyBodyError("spin populations cannot exceed n_sites")
    return math.comb(sites, up) * math.comb(sites, down)


class SpinSectorBasis:
    """Bit-encoded spin-1/2 product basis at fixed number of up spins.

    Bit i is one for spin-up at site i and zero for spin-down. States are
    generated in deterministic combinations order. This is a spin basis,
    not a fermionic occupation basis; no fermionic exchange signs are used.
    """

    __slots__ = (
        "n_sites",
        "n_up",
        "_states",
        "_state_to_index",
        "dimension",
        "max_basis_states",
    )

    def __init__(
        self,
        n_sites: int,
        n_up: int,
        *,
        max_basis_states: int = 250_000,
    ) -> None:
        sites = _integer(n_sites, "n_sites")
        if sites > 63:
            raise ManyBodyError("bit-encoded spin basis currently supports at most 63 sites")
        up = _integer(n_up, "n_up", minimum=0)
        if up > sites:
            raise ManyBodyError("n_up cannot exceed n_sites")
        maximum = _integer(max_basis_states, "max_basis_states")
        dimension = math.comb(sites, up)
        if dimension > maximum:
            raise ManyBodyError(
                f"requested symmetry sector has {dimension:,} states, exceeding "
                f"max_basis_states={maximum:,}; reduce the system/sector or "
                "raise the explicit memory guard"
            )

        states = np.fromiter(
            (
                sum(1 << site for site in occupied)
                for occupied in combinations(range(sites), up)
            ),
            dtype=np.uint64,
            count=dimension,
        )
        states.setflags(write=False)
        self.n_sites = sites
        self.n_up = up
        self._states = states
        self._state_to_index = {
            int(state): index for index, state in enumerate(states)
        }
        self.dimension = dimension
        self.max_basis_states = maximum

    @property
    def magnetization(self) -> float:
        """Total S^z in units where each local spin has S=1/2."""
        return 0.5 * (2 * self.n_up - self.n_sites)

    def state_at(self, basis_index: int) -> int:
        """Return the integer bit pattern at one basis index."""
        index = _integer(basis_index, "basis_index", minimum=0)
        if index >= self.dimension:
            raise ManyBodyError("basis_index is outside the sector")
        return int(self._states[index])

    def index_of_state(self, state: int) -> int:
        """Return the basis index for a bit pattern in this sector."""
        if isinstance(state, (bool, np.bool_)) or not isinstance(
            state, (int, np.integer)
        ):
            raise ManyBodyError("state must be an integer bit pattern")
        value = int(state)
        if value < 0 or value >= (1 << self.n_sites):
            raise ManyBodyError("state bit pattern is outside the spin chain")
        try:
            return self._state_to_index[value]
        except KeyError as exc:
            raise ManyBodyError("state does not belong to this fixed-Sz sector") from exc


def _normalized_state_vector(state: Any, dimension: int) -> np.ndarray:
    """Validate a pure state without silently renormalizing caller input."""
    try:
        vector = np.asarray(state, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ManyBodyError("state must be a finite numeric vector") from exc
    if vector.shape != (dimension,):
        raise ManyBodyError(
            f"state must have shape ({dimension},), got {vector.shape}"
        )
    if not np.all(np.isfinite(vector.real)) or not np.all(np.isfinite(vector.imag)):
        raise ManyBodyError("state must contain only finite amplitudes")
    norm = float(np.vdot(vector, vector).real)
    if not math.isfinite(norm) or not math.isclose(
        norm, 1.0, rel_tol=1.0e-8, abs_tol=1.0e-10
    ):
        raise ManyBodyError(
            f"state must be normalized (squared norm is {norm:.12g}); "
            "QALC does not silently renormalize states"
        )
    return vector


def _subsystem_sites(n_sites: int, sites: Any) -> tuple[int, ...]:
    """Validate and preserve the requested subsystem site ordering."""
    if isinstance(sites, (str, bytes)):
        raise ManyBodyError("subsystem_sites must be a sequence of site indices")
    try:
        values = tuple(sites)
    except TypeError as exc:
        raise ManyBodyError(
            "subsystem_sites must be a sequence of site indices"
        ) from exc
    clean: list[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise ManyBodyError("subsystem site indices must be integers")
        index = int(value)
        if index < 0 or index >= n_sites:
            raise ManyBodyError("subsystem site index is outside the chain")
        if index in clean:
            raise ManyBodyError("subsystem site indices must be unique")
        clean.append(index)
    return tuple(clean)


class HeisenbergChainED:
    r"""Build the spin-1/2 XXZ chain in one fixed-Sz sector.

    The Hamiltonian is

        H = sum_(i,j) [Jxy (Sx_i Sx_j + Sy_i Sy_j) + Jz Sz_i Sz_j]
            + hz sum_i Sz_i,

    where bonds are nearest-neighbour open-chain bonds, with an optional
    periodic closing bond. Spin operators use hbar=1. The XY exchange creates
    off-diagonal matrix elements Jxy/2 between configurations whose spins on a
    bond are opposite. A uniform hz field is constant within a fixed-Sz sector.

    This is an exact finite-sector Hamiltonian followed by sparse Lanczos
    diagonalization; it is not a DMRG or tensor-network implementation.
    """

    def __init__(
        self,
        n_sites: int,
        n_up: int | None = None,
        *,
        exchange_xy: float = 1.0,
        exchange_z: float = 1.0,
        field_z: float = 0.0,
        periodic: bool = False,
        max_basis_states: int = 250_000,
        name: str | None = None,
    ) -> None:
        sites = _integer(n_sites, "n_sites")
        if n_up is None:
            n_up = sites // 2
        up = _integer(n_up, "n_up", minimum=0)
        if up > sites:
            raise ManyBodyError("n_up cannot exceed n_sites")
        if not isinstance(periodic, (bool, np.bool_)):
            raise ManyBodyError("periodic must be boolean")
        is_periodic = bool(periodic)
        if is_periodic and sites < 3:
            raise ManyBodyError(
                "periodic chains require at least 3 sites to avoid ambiguous duplicate bonds"
            )

        jxy = _finite_real(exchange_xy, "exchange_xy")
        jz = _finite_real(exchange_z, "exchange_z")
        hz = _finite_real(field_z, "field_z")
        basis = SpinSectorBasis(
            sites,
            up,
            max_basis_states=max_basis_states,
        )
        bonds = [(site, site + 1) for site in range(sites - 1)]
        if is_periodic:
            bonds.append((sites - 1, 0))

        started = perf_counter()
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        for row, raw_state in enumerate(basis._states):
            state = int(raw_state)
            diagonal = hz * basis.magnetization
            for site_i, site_j in bonds:
                bit_i = (state >> site_i) & 1
                bit_j = (state >> site_j) & 1
                diagonal += jz * (0.25 if bit_i == bit_j else -0.25)
                if jxy != 0.0 and bit_i != bit_j:
                    flipped = state ^ ((1 << site_i) | (1 << site_j))
                    rows.append(row)
                    columns.append(basis._state_to_index[flipped])
                    values.append(0.5 * jxy)
            if diagonal != 0.0:
                rows.append(row)
                columns.append(row)
                values.append(diagonal)

        matrix = sparse.coo_matrix(
            (
                np.asarray(values, dtype=np.complex128),
                (np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)),
            ),
            shape=(basis.dimension, basis.dimension),
            dtype=np.complex128,
        ).tocsr()
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        matrix.sort_indices()
        if not np.all(np.isfinite(matrix.data)):
            raise ManyBodyError("assembled many-body Hamiltonian contains non-finite values")

        model_name = name or f"spin-1/2 XXZ chain (N={sites}, N_up={up})"
        try:
            hamiltonian = Hamiltonian.from_matrix(
                matrix,
                name=model_name,
                term_name="nearest-neighbour XXZ exchange and longitudinal field",
            )
            validation = hamiltonian.validate(require_hermitian=True)
        except HamiltonianError as exc:
            raise ManyBodyError(f"could not create a valid many-body Hamiltonian: {exc}") from exc
        if not validation.valid:
            raise ManyBodyError(
                "assembled XXZ Hamiltonian failed validation: "
                + "; ".join(validation.errors)
            )

        self.n_sites = sites
        self.n_up = up
        self.exchange_xy = jxy
        self.exchange_z = jz
        self.field_z = hz
        self.periodic = is_periodic
        self.bonds = tuple(bonds)
        self.basis = basis
        self.hamiltonian = hamiltonian
        self.validation = validation
        self.build_time_seconds = perf_counter() - started

    @property
    def dimension(self) -> int:
        """Dimension of the fixed-Sz many-body Hilbert-space sector."""
        return self.basis.dimension

    @property
    def nonzero_count(self) -> int:
        """Number of stored nonzero Hamiltonian matrix elements."""
        return self.validation.nonzero_count

    @property
    def csr_storage_bytes(self) -> int:
        """Bytes used by CSR data, index, and row-pointer arrays."""
        matrix = self.hamiltonian.assemble(format="csr")
        return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)

    @property
    def dense_matrix_bytes(self) -> int:
        """Bytes required for a dense complex128 copy of the sector matrix."""
        return int(self.dimension) * int(self.dimension) * np.dtype(np.complex128).itemsize

    def energy_expectation(self, state: Any) -> float:
        """Return the real expectation value <psi|H|psi> in this sector."""
        vector = _normalized_state_vector(state, self.dimension)
        action = self.hamiltonian.assemble(format="csr") @ vector
        expectation = np.vdot(vector, action)
        if not np.isfinite(expectation.real) or not np.isfinite(expectation.imag):
            raise ManyBodyError("energy expectation is non-finite")
        scale = max(1.0, abs(float(expectation.real)))
        if abs(float(expectation.imag)) > 1.0e-10 * scale:
            raise ManyBodyError(
                "energy expectation has a significant imaginary component"
            )
        return float(expectation.real)

    def energy_variance(self, state: Any) -> float:
        """Return <H^2> - <H>^2, a nonnegative eigenstate-convergence metric."""
        vector = _normalized_state_vector(state, self.dimension)
        action = self.hamiltonian.assemble(format="csr") @ vector
        expectation = np.vdot(vector, action)
        if not np.isfinite(expectation.real) or not np.isfinite(expectation.imag):
            raise ManyBodyError("energy expectation is non-finite")
        if abs(float(expectation.imag)) > 1.0e-10 * max(
            1.0, abs(float(expectation.real))
        ):
            raise ManyBodyError(
                "energy expectation has a significant imaginary component"
            )
        second_moment = float(np.vdot(action, action).real)
        if not math.isfinite(second_moment):
            raise ManyBodyError("energy second moment is non-finite")
        variance = second_moment - float(expectation.real) ** 2
        scale = max(1.0, abs(second_moment), float(expectation.real) ** 2)
        if variance < -1.0e-10 * scale:
            raise ManyBodyError(
                f"computed energy variance is significantly negative ({variance:.12g})"
            )
        return float(max(0.0, variance))

    def entanglement_profile(
        self,
        state: Any,
        *,
        max_subsystem_dimension: int = 1024,
    ) -> np.ndarray:
        """Return all contiguous open-chain bipartition entropies in bits.

        For each cut, the smaller side is used to construct the reduced
        density matrix; the entropy is identical for a pure state and its
        complement. The output has N-1 entries for cuts after sites 0..N-2.
        """
        vector = _normalized_state_vector(state, self.dimension)
        profile = np.empty(max(0, self.n_sites - 1), dtype=np.float64)
        for cut in range(1, self.n_sites):
            if cut <= self.n_sites - cut:
                subsystem = tuple(range(cut))
            else:
                subsystem = tuple(range(cut, self.n_sites))
            profile[cut - 1] = self.entanglement_entropy(
                vector,
                subsystem,
                base=2.0,
                max_subsystem_dimension=max_subsystem_dimension,
            )
        return profile

    def spin_expectation(
        self,
        state: Any,
        site: int,
        component: str = "z",
    ) -> float:
        """Return <S^component_site> for a normalized fixed-Sz pure state.

        The x and y expectations vanish identically inside a fixed-total-Sz
        sector because these single-spin operators leave that sector.
        """
        site_index = _integer(site, "site", minimum=0)
        if site_index >= self.n_sites:
            raise ManyBodyError("site is outside the chain")
        if not isinstance(component, str) or component not in {"x", "y", "z"}:
            raise ManyBodyError("component must be one of 'x', 'y', or 'z'")
        vector = _normalized_state_vector(state, self.dimension)
        if component in {"x", "y"}:
            return 0.0
        probabilities = np.abs(vector) ** 2
        magnetization = 0.0
        for index, raw_state in enumerate(self.basis._states):
            spin_z = 0.5 if (int(raw_state) >> site_index) & 1 else -0.5
            magnetization += float(probabilities[index]) * spin_z
        return float(magnetization)

    def spin_correlation(
        self,
        state: Any,
        site_i: int,
        site_j: int,
        component: str = "z",
    ) -> float:
        """Return <S_i^component S_j^component> in the fixed-Sz sector.

        For distinct sites, the x- and y-correlators have identical matrix
        elements within a fixed-Sz sector: pair-creation/annihilation terms
        leave the sector and the spin-exchange terms each contribute 1/4.
        """
        i = _integer(site_i, "site_i", minimum=0)
        j = _integer(site_j, "site_j", minimum=0)
        if i >= self.n_sites or j >= self.n_sites:
            raise ManyBodyError("correlation site is outside the chain")
        if not isinstance(component, str) or component not in {"x", "y", "z"}:
            raise ManyBodyError("component must be one of 'x', 'y', or 'z'")
        vector = _normalized_state_vector(state, self.dimension)
        if i == j:
            return 0.25
        if component == "z":
            probabilities = np.abs(vector) ** 2
            result = 0.0
            for index, raw_state in enumerate(self.basis._states):
                state_bits = int(raw_state)
                spin_i = 0.5 if (state_bits >> i) & 1 else -0.5
                spin_j = 0.5 if (state_bits >> j) & 1 else -0.5
                result += float(probabilities[index]) * spin_i * spin_j
            return float(result)

        flip_mask = (1 << i) | (1 << j)
        result = 0.0j
        for row, raw_state in enumerate(self.basis._states):
            state_bits = int(raw_state)
            if ((state_bits >> i) & 1) == ((state_bits >> j) & 1):
                continue
            column = self.basis._state_to_index[state_bits ^ flip_mask]
            result += 0.25 * np.conjugate(vector[row]) * vector[column]
        return float(result.real)

    def spin_dot_correlation(
        self,
        state: Any,
        site_i: int,
        site_j: int,
    ) -> float:
        """Return <S_i · S_j> using the fixed-Sz identity xx = yy."""
        xx = self.spin_correlation(state, site_i, site_j, "x")
        zz = self.spin_correlation(state, site_i, site_j, "z")
        return float(2.0 * xx + zz)

    def spin_correlation_matrix(
        self,
        state: Any,
        component: str = "z",
    ) -> np.ndarray:
        """Return the symmetric site-by-site correlation matrix."""
        vector = _normalized_state_vector(state, self.dimension)
        result = np.empty((self.n_sites, self.n_sites), dtype=np.float64)
        for i in range(self.n_sites):
            for j in range(i, self.n_sites):
                value = self.spin_correlation(vector, i, j, component)
                result[i, j] = value
                result[j, i] = value
        return result

    def reduced_density_matrix(
        self,
        state: Any,
        subsystem_sites: Any,
        *,
        max_subsystem_dimension: int = 1024,
    ) -> np.ndarray:
        """Return rho_A after tracing out all sites outside subsystem A.

        The subsystem basis follows the order of subsystem_sites, with its
        first listed site stored in bit zero. The density matrix is dense and
        guarded by max_subsystem_dimension. Construction groups amplitudes by
        environment bit pattern, so it does not allocate a full 2**N state
        vector for this symmetry-restricted basis.
        """
        sites = _subsystem_sites(self.n_sites, subsystem_sites)
        maximum = _integer(
            max_subsystem_dimension,
            "max_subsystem_dimension",
        )
        dimension = 1 << len(sites)
        if dimension > maximum:
            raise ManyBodyError(
                f"subsystem dimension {dimension:,} exceeds "
                f"max_subsystem_dimension={maximum:,}"
            )
        vector = _normalized_state_vector(state, self.dimension)
        selected = set(sites)
        complement = tuple(
            site for site in range(self.n_sites) if site not in selected
        )
        groups: dict[int, list[tuple[int, complex]]] = {}
        for basis_index, raw_state in enumerate(self.basis._states):
            state_bits = int(raw_state)
            subsystem_index = sum(
                ((state_bits >> site) & 1) << position
                for position, site in enumerate(sites)
            )
            environment_index = sum(
                ((state_bits >> site) & 1) << position
                for position, site in enumerate(complement)
            )
            groups.setdefault(environment_index, []).append(
                (subsystem_index, complex(vector[basis_index]))
            )

        density = np.zeros((dimension, dimension), dtype=np.complex128)
        for amplitudes in groups.values():
            indices = np.fromiter(
                (item[0] for item in amplitudes),
                dtype=np.int64,
                count=len(amplitudes),
            )
            values = np.fromiter(
                (item[1] for item in amplitudes),
                dtype=np.complex128,
                count=len(amplitudes),
            )
            density[np.ix_(indices, indices)] += np.outer(
                values,
                values.conjugate(),
            )
        density = 0.5 * (density + density.conjugate().T)
        trace = float(np.trace(density).real)
        if not math.isclose(trace, 1.0, rel_tol=1.0e-8, abs_tol=1.0e-10):
            raise ManyBodyError(
                f"reduced density matrix trace is {trace:.12g}, expected 1"
            )
        return density

    def entanglement_spectrum(
        self,
        state: Any,
        subsystem_sites: Any,
        *,
        max_subsystem_dimension: int = 1024,
    ) -> np.ndarray:
        """Return reduced-density-matrix eigenvalues in descending order."""
        density = self.reduced_density_matrix(
            state,
            subsystem_sites,
            max_subsystem_dimension=max_subsystem_dimension,
        )
        values = np.linalg.eigvalsh(density)
        values = np.clip(values, 0.0, 1.0)
        return np.asarray(values[::-1], dtype=np.float64)

    def entanglement_entropy(
        self,
        state: Any,
        subsystem_sites: Any,
        *,
        base: float = 2.0,
        max_subsystem_dimension: int = 1024,
    ) -> float:
        """Return von Neumann entropy S_A = -Tr(rho_A log_base rho_A)."""
        logarithm_base = _finite_real(base, "base")
        if logarithm_base <= 0.0 or math.isclose(logarithm_base, 1.0):
            raise ManyBodyError("entropy logarithm base must be positive and not 1")
        spectrum = self.entanglement_spectrum(
            state,
            subsystem_sites,
            max_subsystem_dimension=max_subsystem_dimension,
        )
        positive = spectrum[spectrum > 0.0]
        if positive.size == 0:
            return 0.0
        return float(-np.sum(positive * np.log(positive)) / math.log(logarithm_base))

    def lowest_eigenpairs(
        self,
        k: int = 1,
        *,
        tolerance: float = 1.0e-10,
        max_iterations: int | None = None,
    ) -> EigenResult:
        """Compute the lowest k eigenpairs using QALC's guarded sparse solver."""
        try:
            return self.hamiltonian.eigenpairs(
                k=k,
                which="SA",
                tolerance=tolerance,
                max_iterations=max_iterations,
                dense_limit=512,
            )
        except (HamiltonianError, ValueError) as exc:
            raise ManyBodyError(f"many-body eigensolve failed: {exc}") from exc


__all__ = [
    "HeisenbergChainED",
    "ManyBodyError",
    "SpinSectorBasis",
    "hubbard_sector_dimension",
    "spin_sector_dimension",
]
