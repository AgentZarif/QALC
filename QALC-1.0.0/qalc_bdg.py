"""Nambu-space and Bogoliubov--de Gennes tools for finite lattice models.

Convention used throughout this module
--------------------------------------
The Nambu spinor is Psi = (c_0, ..., c_{N-1}, c_0^dagger, ..., c_{N-1}^dagger)^T.
For a Hermitian normal-state matrix h and an antisymmetric pairing matrix
Delta (Delta^T = -Delta), the Hermitian first-quantized BdG matrix is

    H_BdG = [[h, Delta], [-Delta.conj(), -h.conj()]].

The particle-hole operator is C = tau_x K, so
    tau_x H_BdG.conj() tau_x = -H_BdG.

This is one explicit convention, not a convention-independent block formula.
The module also provides basis-aware spin-singlet and spin-triplet pairing
constructors for QALC SiteBasis objects. Pairing is still a static mean-field
input: no self-consistent gap equation or many-body interaction solver is
included.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh


class BdGError(ValueError):
    """Raised when a Nambu/BdG matrix violates the declared convention."""


def _finite_real(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise BdGError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise BdGError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result):
        raise BdGError(f"{name} must be a finite real number")
    return result


def _finite_complex(value: complex, name: str) -> complex:
    if isinstance(value, (bool, np.bool_)):
        raise BdGError(f"{name} must be a finite complex number")
    try:
        result = complex(value)
    except (TypeError, ValueError) as exc:
        raise BdGError(f"{name} must be a finite complex number") from exc
    if not (math.isfinite(result.real) and math.isfinite(result.imag)):
        raise BdGError(f"{name} must be a finite complex number")
    return result


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise BdGError(f"{name} must be a positive integer")
    return int(value)


def _as_csr(matrix, name: str) -> sparse.csr_matrix:
    try:
        result = sparse.csr_matrix(matrix, dtype=np.complex128)
    except Exception as exc:
        raise BdGError(f"{name} must be convertible to a finite square matrix") from exc
    if result.ndim != 2 or result.shape[0] == 0 or result.shape[0] != result.shape[1]:
        raise BdGError(f"{name} must be non-empty and square")
    if not np.all(np.isfinite(result.data)):
        raise BdGError(f"{name} must contain only finite values")
    result.eliminate_zeros()
    return result


def _relative_residual(a: sparse.spmatrix, b: sparse.spmatrix) -> float:
    denominator = max(
        float(sparse.linalg.norm(a)),
        float(sparse.linalg.norm(b)),
        np.finfo(np.float64).tiny,
    )
    return float(sparse.linalg.norm(a - b) / denominator)


def _normal_matrix(value) -> sparse.csr_matrix:
    # Accept QALC's composable Hamiltonian object without importing it here.
    assembled = value.assemble() if hasattr(value, "assemble") and callable(value.assemble) else value
    return _as_csr(assembled, "normal_hamiltonian")


@dataclass(frozen=True)
class NambuBasis:
    """Particle-first, hole-second basis for N single-particle electron states."""

    n_states: int

    def __post_init__(self) -> None:
        _positive_integer(self.n_states, "n_states")

    @classmethod
    def from_site_basis(cls, electron_basis) -> "NambuBasis":
        """Construct the Nambu dimension associated with a QALC SiteBasis."""
        try:
            from qalc_basis import SiteBasis
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise BdGError("qalc_basis is required for SiteBasis conversion") from exc
        if not isinstance(electron_basis, SiteBasis):
            raise BdGError("electron_basis must be a qalc_basis.SiteBasis")
        return cls(electron_basis.dimension)

    @property
    def dimension(self) -> int:
        return 2 * self.n_states

    def particle_index(self, state: int) -> int:
        if isinstance(state, (bool, np.bool_)) or not isinstance(state, (int, np.integer)):
            raise BdGError("state index must be an integer")
        value = int(state)
        if not 0 <= value < self.n_states:
            raise BdGError("particle state index is outside the basis")
        return value

    def hole_index(self, state: int) -> int:
        return self.n_states + self.particle_index(state)


def particle_hole_unitary(n_states: int) -> sparse.csr_matrix:
    """Return tau_x in the particle-first Nambu basis; C = tau_x K."""
    n = _positive_integer(n_states, "n_states")
    identity = sparse.identity(n, format="csr", dtype=np.complex128)
    zero = sparse.csr_matrix((n, n), dtype=np.complex128)
    return sparse.bmat([[zero, identity], [identity, zero]], format="csr")


def bdg_hamiltonian(
    normal_hamiltonian,
    pairing,
    *,
    chemical_potential: float = 0.0,
    tolerance: float = 1.0e-10,
) -> sparse.csr_matrix:
    """Assemble a BdG matrix from h and antisymmetric Delta.

    ``normal_hamiltonian`` is the Hermitian single-particle matrix before the
    chemical-potential shift. ``pairing`` is the upper-right block Delta and
    must obey Delta.T = -Delta. The returned matrix is CSR and follows the
    convention stated in this module's docstring.
    """
    mu = _finite_real(chemical_potential, "chemical_potential")
    tol = _finite_real(tolerance, "tolerance")
    if tol <= 0:
        raise BdGError("tolerance must be strictly positive")
    h = _normal_matrix(normal_hamiltonian)
    delta = _as_csr(pairing, "pairing")
    if h.shape != delta.shape:
        raise BdGError("normal_hamiltonian and pairing dimensions must match")
    identity = sparse.identity(h.shape[0], format="csr", dtype=np.complex128)
    h = (h - mu * identity).tocsr()
    hermitian_residual = _relative_residual(h, h.getH())
    if hermitian_residual > tol:
        raise BdGError(f"normal_hamiltonian must be Hermitian (residual {hermitian_residual:.3e})")
    antisymmetry_residual = _relative_residual(delta, -delta.transpose())
    if antisymmetry_residual > tol:
        raise BdGError(f"pairing must be antisymmetric (residual {antisymmetry_residual:.3e})")
    result = sparse.bmat(
        [[h, delta], [-delta.conjugate(), -h.conjugate()]],
        format="csr",
        dtype=np.complex128,
    )
    result.eliminate_zeros()
    return result


def particle_hole_residual(bdg_matrix, *, tolerance: float = 1.0e-10) -> float:
    """Return relative residual of tau_x H* tau_x = -H.

    The input must be an even-dimensional square matrix. The tolerance is
    used as a validation parameter for finiteness/positivity, not as a pass/fail
    cutoff; callers can compare the returned residual to their own threshold.
    """
    tol = _finite_real(tolerance, "tolerance")
    if tol <= 0:
        raise BdGError("tolerance must be strictly positive")
    h = _as_csr(bdg_matrix, "bdg_matrix")
    if h.shape[0] % 2:
        raise BdGError("BdG matrix dimension must be even")
    n = h.shape[0] // 2
    tau_x = particle_hole_unitary(n)
    return _relative_residual(tau_x @ h.conjugate() @ tau_x, -h)


def kitaev_chain_pairing(
    n_sites: int,
    pairing: complex,
    *,
    boundary: Literal["open", "periodic"] = "open",
) -> sparse.csr_matrix:
    """Nearest-neighbour spinless p-wave pairing matrix (Delta.T = -Delta)."""
    n = _positive_integer(n_sites, "n_sites")
    if boundary not in {"open", "periodic"}:
        raise BdGError("boundary must be 'open' or 'periodic'")
    if boundary == "periodic" and n < 3:
        raise BdGError("periodic Kitaev chain requires at least 3 sites")
    value = _finite_complex(pairing, "pairing")
    rows: list[int] = []
    cols: list[int] = []
    data: list[complex] = []
    bonds = [(j, j + 1) for j in range(n - 1)]
    if boundary == "periodic":
        bonds.append((n - 1, 0))
    for left, right in bonds:
        rows.extend((left, right))
        cols.extend((right, left))
        data.extend((value, -value))
    return sparse.coo_matrix((data, (rows, cols)), shape=(n, n), dtype=np.complex128).tocsr()


def kitaev_chain_bdg(
    n_sites: int,
    *,
    hopping: float = 1.0,
    chemical_potential: float = 0.0,
    pairing: complex = 1.0,
    boundary: Literal["open", "periodic"] = "open",
) -> sparse.csr_matrix:
    """Build the spinless Kitaev chain in the module's declared Nambu convention.

    The normal-state matrix has onsite energy -mu and real nearest-neighbour
    hopping -t. Pairing is oriented as Delta[j,j+1] = +Delta and
    Delta[j+1,j] = -Delta. Periodic boundaries add the oriented wraparound
    bond; open boundaries support finite-chain edge-mode checks.
    """
    n = _positive_integer(n_sites, "n_sites")
    t = _finite_real(hopping, "hopping")
    mu = _finite_real(chemical_potential, "chemical_potential")
    if boundary not in {"open", "periodic"}:
        raise BdGError("boundary must be 'open' or 'periodic'")
    if boundary == "periodic" and n < 3:
        raise BdGError("periodic Kitaev chain requires at least 3 sites")
    rows = list(range(n))
    cols = list(range(n))
    data: list[complex] = [complex(-mu)] * n
    bonds = [(j, j + 1) for j in range(n - 1)]
    if boundary == "periodic":
        bonds.append((n - 1, 0))
    for left, right in bonds:
        rows.extend((left, right))
        cols.extend((right, left))
        data.extend((-t, -t))
    normal = sparse.coo_matrix((data, (rows, cols)), shape=(n, n), dtype=np.complex128).tocsr()
    pairing_matrix = kitaev_chain_pairing(n, pairing, boundary=boundary)
    return bdg_hamiltonian(normal, pairing_matrix)


def kitaev_bloch_hamiltonian(
    momentum: float,
    *,
    hopping: float = 1.0,
    chemical_potential: float = 0.0,
    pairing: complex = 1.0,
) -> np.ndarray:
    """Return the 2x2 Bloch BdG matrix for the translation-invariant chain."""
    k = _finite_real(momentum, "momentum")
    t = _finite_real(hopping, "hopping")
    mu = _finite_real(chemical_potential, "chemical_potential")
    delta = _finite_complex(pairing, "pairing")
    xi = -2.0 * t * math.cos(k) - mu
    off_diagonal = 2.0j * delta * math.sin(k)
    return np.asarray(
        [[xi, off_diagonal], [-off_diagonal.conjugate(), -xi]],
        dtype=np.complex128,
    )


def kitaev_positive_energy(
    momentum: float,
    *,
    hopping: float = 1.0,
    chemical_potential: float = 0.0,
    pairing: complex = 1.0,
) -> float:
    """Analytic non-negative Bloch energy |E(k)| of the Kitaev chain."""
    matrix = kitaev_bloch_hamiltonian(
        momentum, hopping=hopping, chemical_potential=chemical_potential, pairing=pairing
    )
    xi = float(matrix[0, 0].real)
    off = complex(matrix[0, 1])
    return float(math.sqrt(xi * xi + abs(off) ** 2))


def kitaev_is_topological(
    *, hopping: float = 1.0, chemical_potential: float = 0.0, pairing: complex = 1.0
) -> bool:
    """Return the gapped spinless-chain criterion |mu| < 2|t|, Delta != 0."""
    t = _finite_real(hopping, "hopping")
    mu = _finite_real(chemical_potential, "chemical_potential")
    delta = _finite_complex(pairing, "pairing")
    return bool(abs(t) > 0.0 and abs(delta) > 0.0 and abs(mu) < 2.0 * abs(t))


def majorana_edge_diagnostics(
    bdg_matrix,
    *,
    edge_sites: int = 2,
    zero_tolerance: float = 1.0e-7,
    n_modes: int = 4,
    dense_limit: int = 512,
) -> dict:
    """Quantify near-zero BdG modes and their combined boundary weight.

    This reports numerical near-zero eigenvectors and probability weight on
    both ends. It does *not* by itself prove a topological phase or establish
    a protected Majorana mode. For large matrices, a sparse smallest-magnitude
    eigensolver is used.
    """
    h = _as_csr(bdg_matrix, "bdg_matrix")
    dim = h.shape[0]
    if dim % 2:
        raise BdGError("BdG matrix dimension must be even")
    n = dim // 2
    edge = _positive_integer(edge_sites, "edge_sites")
    if 2 * edge > n:
        raise BdGError("edge_sites cannot cover more than the full chain")
    tol = _finite_real(zero_tolerance, "zero_tolerance")
    if tol <= 0:
        raise BdGError("zero_tolerance must be strictly positive")
    count = _positive_integer(n_modes, "n_modes")
    limit = _positive_integer(dense_limit, "dense_limit")
    hermiticity = _relative_residual(h, h.getH())
    if hermiticity > 1.0e-10:
        raise BdGError(f"BdG matrix must be Hermitian (residual {hermiticity:.3e})")
    ph_residual = particle_hole_residual(h)
    if ph_residual > 1.0e-10:
        raise BdGError(f"BdG matrix violates the declared particle-hole convention (residual {ph_residual:.3e})")
    if dim <= max(limit, 3):
        eigenvalues, eigenvectors = np.linalg.eigh(h.toarray())
        selected = np.argsort(np.abs(eigenvalues))[: min(count, dim)]
        eigenvalues = eigenvalues[selected]
        eigenvectors = eigenvectors[:, selected]
    else:
        k = min(count, dim - 2)
        eigenvalues, eigenvectors = eigsh(h, k=k, which="SM")
        selected = np.argsort(np.abs(eigenvalues))
        eigenvalues = eigenvalues[selected]
        eigenvectors = eigenvectors[:, selected]
    modes = []
    for index, energy in enumerate(eigenvalues):
        vector = eigenvectors[:, index]
        site_weight = np.abs(vector[:n]) ** 2 + np.abs(vector[n:]) ** 2
        norm = float(np.sum(site_weight))
        if norm <= 0.0 or not math.isfinite(norm):
            raise BdGError("eigensolver returned a mode with invalid norm")
        site_weight = site_weight / norm
        left_weight = float(np.sum(site_weight[:edge]))
        right_weight = float(np.sum(site_weight[-edge:]))
        modes.append(
            {
                "energy": float(energy),
                "near_zero": bool(abs(float(energy)) <= tol),
                "left_edge_weight": left_weight,
                "right_edge_weight": right_weight,
                "total_edge_weight": left_weight + right_weight,
            }
        )
    return {
        "n_sites": n,
        "bdg_dimension": dim,
        "near_zero_mode_count": sum(mode["near_zero"] for mode in modes),
        "minimum_absolute_energy": float(np.min(np.abs(eigenvalues))),
        "zero_tolerance": tol,
        "edge_sites_per_side": edge,
        "particle_hole_relative_frobenius_residual": ph_residual,
        "modes": modes,
        "interpretation": "NUMERICAL_NEAR_ZERO_AND_BOUNDARY_WEIGHT_ONLY",
    }


# ---------------------------------------------------------------------------
# Spinful pairing constructors
# ---------------------------------------------------------------------------

def _require_site_basis(basis, *, require_spin_pairs: bool = True):
    """Validate a SiteBasis without making it a requirement for spinless users."""
    try:
        from qalc_basis import SiteBasis
    except ImportError as exc:  # pragma: no cover - package dependency guard
        raise BdGError("qalc_basis is required for spinful pairing constructors") from exc
    if not isinstance(basis, SiteBasis):
        raise BdGError("basis must be a qalc_basis.SiteBasis")
    if require_spin_pairs and not basis.spin_pairs:
        raise BdGError("spinful pairing requires at least one declared spin pair")
    return basis


def _site_amplitudes(amplitude, n_sites: int, name: str) -> np.ndarray:
    """Accept one complex scalar or one complex amplitude per geometry site."""
    if np.isscalar(amplitude):
        value = _finite_complex(amplitude, name)
        return np.full(n_sites, value, dtype=np.complex128)
    try:
        values = np.asarray(amplitude, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise BdGError(f"{name} must be a finite scalar or one value per site") from exc
    if values.shape != (n_sites,) or not np.all(np.isfinite(values)):
        raise BdGError(f"{name} must be a finite scalar or an array with shape ({n_sites},)")
    return values


def _validated_oriented_bonds(basis, bonds) -> tuple[tuple[int, int], ...]:
    """Validate unique unoriented site bonds while preserving their orientation."""
    try:
        raw_bonds = tuple(bonds)
    except TypeError as exc:
        raise BdGError("bonds must be an iterable of (left_site, right_site) pairs") from exc
    clean: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for raw in raw_bonds:
        try:
            pair = tuple(raw)
        except TypeError as exc:
            raise BdGError("each bond must contain exactly two site indices") from exc
        if len(pair) != 2:
            raise BdGError("each bond must contain exactly two site indices")
        left, right = pair
        for index in (left, right):
            if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
                raise BdGError("bond site indices must be integers")
        left, right = int(left), int(right)
        if left < 0 or right < 0 or left >= basis.n_sites or right >= basis.n_sites:
            raise BdGError("bond site index is outside the geometry")
        if left == right:
            raise BdGError("pairing bonds cannot connect a site to itself")
        key = (min(left, right), max(left, right))
        if key in seen:
            raise BdGError("duplicate unoriented pairing bond")
        seen.add(key)
        clean.append((left, right))
    if not clean:
        raise BdGError("at least one pairing bond is required")
    return tuple(clean)


def onsite_spin_singlet_pairing(basis, amplitude) -> sparse.csr_matrix:
    """Build onsite spin-singlet pairing for every declared local spin pair.

    ``basis`` is a :class:`qalc_basis.SiteBasis`. For each site's declared
    ``(up, down)`` pair, the local block is ``amplitude * i sigma_y``. The
    amplitude may be a scalar or a finite complex array with one value per
    geometry site. In an orbital×spin basis, each declared orbital spin pair
    receives the same site-dependent amplitude; no inter-orbital pairing is
    inferred.
    """
    basis = _require_site_basis(basis)
    amplitudes = _site_amplitudes(amplitude, basis.n_sites, "amplitude")
    rows: list[int] = []
    cols: list[int] = []
    data: list[complex] = []
    for site, value in enumerate(amplitudes):
        offset = site * basis.n_internal
        for up, down in basis.spin_pairs:
            i, j = offset + up, offset + down
            rows.extend((i, j))
            cols.extend((j, i))
            data.extend((value, -value))
    return sparse.coo_matrix(
        (np.asarray(data, dtype=np.complex128), (rows, cols)),
        shape=(basis.dimension, basis.dimension), dtype=np.complex128,
    ).tocsr()


def bond_spin_singlet_pairing(basis, bonds, amplitudes=1.0) -> sparse.csr_matrix:
    """Build even-spatial-parity spin-singlet pairing on selected bonds.

    ``bonds`` is an iterable of oriented ``(left_site, right_site)`` pairs;
    the singlet is symmetric under reversing the spatial bond, while its
    spin matrix ``i sigma_y`` is antisymmetric. ``amplitudes`` is either one
    complex scalar or one value per supplied bond. Each declared local spin
    pair is paired within itself; cross-orbital pairing is not guessed.
    """
    basis = _require_site_basis(basis)
    clean_bonds = _validated_oriented_bonds(basis, bonds)
    values = _site_amplitudes(amplitudes, len(clean_bonds), "amplitudes")
    rows: list[int] = []
    cols: list[int] = []
    data: list[complex] = []
    for (left, right), value in zip(clean_bonds, values):
        left_offset = left * basis.n_internal
        right_offset = right * basis.n_internal
        for up, down in basis.spin_pairs:
            lu, ld = left_offset + up, left_offset + down
            ru, rd = right_offset + up, right_offset + down
            # Spatially symmetric singlet: both bond orientations carry the
            # same scalar, while the spin indices carry the antisymmetric sign.
            rows.extend((lu, ld, ru, rd))
            cols.extend((rd, ru, ld, lu))
            data.extend((value, -value, value, -value))
    return sparse.coo_matrix(
        (np.asarray(data, dtype=np.complex128), (rows, cols)),
        shape=(basis.dimension, basis.dimension), dtype=np.complex128,
    ).tocsr()


def _triplet_spin_matrix(d_vector) -> np.ndarray:
    """Return (d·sigma) i sigma_y, symmetric in the spin indices."""
    try:
        d = np.asarray(d_vector, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise BdGError("d_vector must contain three finite complex components") from exc
    if d.shape != (3,) or not np.all(np.isfinite(d)):
        raise BdGError("d_vector must contain exactly three finite complex components")
    dx, dy, dz = (complex(value) for value in d)
    matrix = np.asarray(
        [[-dx + 1j * dy, dz], [dz, dx + 1j * dy]],
        dtype=np.complex128,
    )
    if np.linalg.norm(matrix - matrix.T) > 1e-13 * max(1.0, np.linalg.norm(matrix)):
        raise BdGError("internal triplet spin matrix is not symmetric")
    if np.linalg.norm(matrix) <= 0.0:
        raise BdGError("d_vector must be non-zero")
    return matrix


def bond_spin_triplet_pairing(
    basis, bonds, amplitudes=1.0, *, d_vector=(0.0, 0.0, 1.0)
) -> sparse.csr_matrix:
    """Build odd-spatial-parity spin-triplet pairing on oriented site bonds.

    The triplet spin matrix is ``(d·sigma) i sigma_y`` and is symmetric.
    Therefore the spatial/bond amplitude is antisymmetric: reversing a bond
    changes its sign. ``d_vector`` is an explicit three-component complex
    vector in spin space; no direction is inferred from geometry. A scalar
    or one complex amplitude per bond is accepted. This constructor applies
    independently to every declared spin pair in an orbital×spin basis.
    """
    basis = _require_site_basis(basis)
    clean_bonds = _validated_oriented_bonds(basis, bonds)
    values = _site_amplitudes(amplitudes, len(clean_bonds), "amplitudes")
    spin_matrix = _triplet_spin_matrix(d_vector)
    rows: list[int] = []
    cols: list[int] = []
    data: list[complex] = []
    for (left, right), value in zip(clean_bonds, values):
        left_offset = left * basis.n_internal
        right_offset = right * basis.n_internal
        for up, down in basis.spin_pairs:
            indices = (up, down)
            for alpha in range(2):
                for beta in range(2):
                    spin_value = value * spin_matrix[alpha, beta]
                    if spin_value == 0:
                        continue
                    i = left_offset + indices[alpha]
                    j = right_offset + indices[beta]
                    rows.extend((i, j))
                    cols.extend((j, i))
                    data.extend((spin_value, -spin_value))
    return sparse.coo_matrix(
        (np.asarray(data, dtype=np.complex128), (rows, cols)),
        shape=(basis.dimension, basis.dimension), dtype=np.complex128,
    ).tocsr()


def site_basis_bdg_hamiltonian(
    electron_basis, normal_hamiltonian, pairing, *, chemical_potential: float = 0.0,
    tolerance: float = 1.0e-10,
) -> sparse.csr_matrix:
    """Assemble BdG from a SiteBasis and reject electron-dimension mismatches."""
    basis = _require_site_basis(electron_basis, require_spin_pairs=False)
    h = _normal_matrix(normal_hamiltonian)
    if h.shape != (basis.dimension, basis.dimension):
        raise BdGError(
            f"normal_hamiltonian dimension {h.shape} does not match electron basis "
            f"dimension {basis.dimension}"
        )
    delta = _as_csr(pairing, "pairing")
    if delta.shape != (basis.dimension, basis.dimension):
        raise BdGError("pairing dimension does not match electron basis")
    return bdg_hamiltonian(
        h, delta, chemical_potential=chemical_potential, tolerance=tolerance
    )


def bdg_time_reversal_unitary(electron_basis) -> sparse.csr_matrix:
    """Return the Nambu-space unitary U for spinful T=U K.

    The electron basis must fully declare its spin pairs. For particle-first
    Nambu order (electron states followed by their holes), QALC uses
    ``U_BdG = block_diag(U_electron, U_electron.conj())``. This is the
    antiunitary time-reversal representation; complex conjugation is applied
    by the caller when checking a matrix symmetry.
    """
    basis = _require_site_basis(electron_basis)
    from qalc_symmetry import spinful_time_reversal_unitary
    electron_u = spinful_time_reversal_unitary(basis)
    return sparse.block_diag(
        (electron_u, electron_u.conjugate()), format="csr", dtype=np.complex128
    )


def bdg_time_reversal_residual(bdg_matrix, unitary, *, tolerance: float = 1.0e-10) -> float:
    """Return the relative residual of U H* U† = H in Nambu space."""
    tol = _finite_real(tolerance, "tolerance")
    if tol <= 0:
        raise BdGError("tolerance must be strictly positive")
    h = _as_csr(bdg_matrix, "bdg_matrix")
    u = _as_csr(unitary, "unitary")
    if u.shape != h.shape:
        raise BdGError("time-reversal unitary dimension must match BdG matrix")
    identity = sparse.identity(h.shape[0], format="csr", dtype=np.complex128)
    unitary_residual = _relative_residual(u.getH() @ u, identity)
    if unitary_residual > tol:
        raise BdGError(f"time-reversal operator must be unitary (residual {unitary_residual:.3e})")
    return _relative_residual(u @ h.conjugate() @ u.getH(), h)
