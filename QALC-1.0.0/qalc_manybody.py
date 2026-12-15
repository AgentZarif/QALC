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
