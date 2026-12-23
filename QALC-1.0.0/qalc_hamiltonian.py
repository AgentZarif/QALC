"""Composable sparse Hamiltonians and guarded eigensolvers for QALC.

This module is an additive foundation for QALC's general Hamiltonian layer.
It deliberately does not assume a lattice, spatial dimension, particle type,
or physical interpretation: callers provide finite matrices and may compose
independent terms.  Sparse CSR storage is the default throughout.

The generalized eigenproblem H c = E S c is supported for non-orthogonal
bases.  Structural validation checks that S is Hermitian; positive-definiteness
is checked densely for modest dimensions; before solving larger generalized
problems, QALC performs a sparse smallest-eigenvalue estimate. This is a
numerical preflight, not a formal proof that S is positive definite.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Iterable, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg, sparse
from scipy.sparse.linalg import ArpackNoConvergence, eigsh, norm as sparse_norm


_COMPLEX = np.complex128
_DENSE_OVERLAP_CHECK_LIMIT = 256
_DENSE_EIGENSOLVE_LIMIT = 512


class HamiltonianError(ValueError):
    """Raised when a Hamiltonian model is malformed or violates a contract."""


def _finite_complex(value: complex, label: str) -> complex:
    try:
        number = complex(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HamiltonianError(f"{label} must be a finite scalar") from exc
    if not (math.isfinite(number.real) and math.isfinite(number.imag)):
        raise HamiltonianError(f"{label} must be finite")
    return number


def _matrix_to_csr(matrix: ArrayLike | sparse.spmatrix, label: str) -> sparse.csr_matrix:
    """Copy a finite, non-empty square matrix into canonical complex CSR form."""
    try:
        if sparse.issparse(matrix):
            result = sparse.csr_matrix(matrix, dtype=_COMPLEX, copy=True)
        else:
            array = np.asarray(matrix)
            if array.ndim != 2:
                raise HamiltonianError(f"{label} must be a two-dimensional square matrix")
            result = sparse.csr_matrix(np.asarray(array, dtype=_COMPLEX))
    except (TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, HamiltonianError):
            raise
        raise HamiltonianError(f"{label} could not be converted to a numeric matrix") from exc

    if result.ndim != 2 or result.shape[0] == 0 or result.shape[0] != result.shape[1]:
        raise HamiltonianError(f"{label} must be a non-empty square matrix")
    if not bool(np.all(np.isfinite(result.data))):
        raise HamiltonianError(f"{label} must contain only finite values")
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    if not bool(np.all(np.isfinite(result.data))):
        raise HamiltonianError(
            f"{label} contains non-finite values after duplicate entries were combined"
        )
    return result


def _unit_vector_and_log_norm(vector: NDArray[np.complex128]) -> tuple[NDArray[np.complex128], float]:
    """Return a unit vector and log(norm), avoiding scale-dependent under/overflow."""
    if not bool(np.all(np.isfinite(vector))):
        raise HamiltonianError("eigenpair residual input contains non-finite values")
    component_scale = float(
        max(
            np.max(np.abs(vector.real)),
            np.max(np.abs(vector.imag)),
        )
    )
    if component_scale == 0.0:
        return np.zeros_like(vector, dtype=np.complex128), -math.inf
    scaled = np.asarray(vector / component_scale, dtype=np.complex128)
    scaled_norm = float(np.linalg.norm(scaled))
    if not math.isfinite(scaled_norm) or scaled_norm <= 0.0:
        raise HamiltonianError("could not compute a finite eigenpair residual scale")
    return scaled / scaled_norm, math.log(component_scale) + math.log(scaled_norm)


def _relative_generalized_residual(
    h_vector: NDArray[np.complex128],
    energy: float,
    s_vector: NDArray[np.complex128],
) -> float:
    """Compute ||Hv-E Sv||/(||Hv||+|E| ||Sv||) without unit-scale bias."""
    h_unit, h_log_norm = _unit_vector_and_log_norm(h_vector)
    s_unit, s_log_norm = _unit_vector_and_log_norm(s_vector)
    if not math.isfinite(energy):
        raise HamiltonianError("eigenvalue is non-finite during residual evaluation")

    h_log = h_log_norm
    s_log = -math.inf if energy == 0.0 or s_log_norm == -math.inf else (
        math.log(abs(energy)) + s_log_norm
    )
    common_log = max(h_log, s_log)
    if common_log == -math.inf:
        return 0.0

    h_weight = 0.0 if h_log == -math.inf else math.exp(h_log - common_log)
    s_weight = 0.0 if s_log == -math.inf else math.exp(s_log - common_log)
    denominator = h_weight + s_weight
    if denominator == 0.0 or not math.isfinite(denominator):
        raise HamiltonianError("eigenpair residual denominator is invalid")
    sign = 0.0 if energy == 0.0 else math.copysign(1.0, energy)
    difference = h_weight * h_unit - (sign * s_weight) * s_unit
    residual = float(np.linalg.norm(difference) / denominator)
    if not math.isfinite(residual):
        raise HamiltonianError("eigenpair residual is non-finite")
    return residual


def _relative_hermiticity_residual(matrix: sparse.csr_matrix) -> float:
    """Compute ||H-H†||_F/||H||_F without squaring or scaling the raw entries."""
    if matrix.nnz == 0:
        return 0.0
    data = matrix.data
    # Component-wise scaling avoids overflow in abs(a + ib) for extreme values.
    scale = float(max(np.max(np.abs(data.real)), np.max(np.abs(data.imag))))
    if scale == 0.0:
        return 0.0
    scaled = matrix / scale
    scaled_norm = float(sparse_norm(scaled, ord="fro"))
    difference_norm = float(sparse_norm(scaled - scaled.getH(), ord="fro"))
    if not math.isfinite(scaled_norm) or scaled_norm <= 0.0:
        raise HamiltonianError("could not compute a finite Hermiticity residual scale")
    if not math.isfinite(difference_norm):
        raise HamiltonianError("could not compute a finite Hermiticity difference norm")
    # The uniform scale cancels in the ratio, so the audit is independent of
    # the chosen energy unit and does not silently become absolute for ||H||<1.
    return float(difference_norm / scaled_norm)


class HamiltonianTerm:
    """One named matrix contribution to a Hamiltonian.

    A term stores a defensive CSR copy.  ``coefficient`` may be complex, so
    non-Hermitian models can be represented; Hermiticity is assessed on the
    assembled Hamiltonian rather than incorrectly requiring every term to be
    Hermitian in isolation.
    """

    __slots__ = ("_name", "_coefficient", "_matrix")

    def __init__(
        self,
        name: str,
        matrix: ArrayLike | sparse.spmatrix,
        coefficient: complex = 1.0,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise HamiltonianError("term name must be a non-empty string")
        self._name = name.strip()
        self._coefficient = _finite_complex(coefficient, "term coefficient")
        self._matrix = _matrix_to_csr(matrix, f"term '{self._name}' matrix")

    @property
    def name(self) -> str:
        return self._name

    @property
    def coefficient(self) -> complex:
        return self._coefficient

    @property
    def dimension(self) -> int:
        return int(self._matrix.shape[0])

    @property
    def matrix(self) -> sparse.csr_matrix:
        """Return a defensive sparse copy of the term matrix."""
        return self._matrix.copy()


@dataclass(frozen=True)
class HamiltonianValidation:
    """Machine-readable structural and Hermiticity audit."""

    valid: bool
    dimension: int
    term_count: int
    nonzero_count: int
    hermiticity_residual: float
    overlap_hermiticity_residual: float | None
    overlap_min_eigenvalue: float | None
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def status(self) -> str:
        if not self.valid:
            return "INVALID"
        return "VALID_WITH_WARNINGS" if self.warnings else "VALID"

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "valid": self.valid,
            "dimension": self.dimension,
            "term_count": self.term_count,
            "nonzero_count": self.nonzero_count,
            "hermiticity_residual": self.hermiticity_residual,
            "overlap_hermiticity_residual": self.overlap_hermiticity_residual,
            "overlap_min_eigenvalue": self.overlap_min_eigenvalue,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class EigenResult:
    """Eigenpairs plus residual diagnostics for H v = E S v."""

    eigenvalues: NDArray[np.float64]
    eigenvectors: NDArray[np.complex128]
    residuals: NDArray[np.float64]
    orthogonality_residual: float
    method: str
    generalized: bool
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the public result record and freeze defensive array copies."""
        try:
            raw_values = np.asarray(self.eigenvalues)
            raw_vectors = np.asarray(self.eigenvectors)
            raw_residuals = np.asarray(self.residuals)
            if raw_values.dtype.kind == "c" and np.any(raw_values.imag != 0.0):
                raise HamiltonianError("eigenvalues must be real for a Hermitian eigensystem")
            if raw_residuals.dtype.kind == "c" and np.any(raw_residuals.imag != 0.0):
                raise HamiltonianError("eigenpair residuals must be real-valued")
            if raw_values.dtype.kind == "b" or raw_residuals.dtype.kind == "b":
                raise HamiltonianError("eigenvalues and residuals must be numeric, not boolean")
            values = np.array(raw_values, dtype=np.float64, copy=True)
            vectors = np.array(raw_vectors, dtype=np.complex128, copy=True)
            residuals = np.array(raw_residuals, dtype=np.float64, copy=True)
        except HamiltonianError:
            raise
        except (TypeError, ValueError, OverflowError) as exc:
            raise HamiltonianError("eigenpair arrays must contain numeric values") from exc

        if values.ndim != 1 or values.size < 1:
            raise HamiltonianError("eigenvalues must be a non-empty one-dimensional array")
        if (
            vectors.ndim != 2
            or vectors.shape[0] < 1
            or vectors.shape[1] != values.size
        ):
            raise HamiltonianError(
                "eigenvectors must be a two-dimensional array with one column per eigenvalue"
            )
        if residuals.ndim != 1 or residuals.shape != values.shape:
            raise HamiltonianError(
                "residuals must be one-dimensional with one value per eigenvalue"
            )
        if not (
            np.all(np.isfinite(values))
            and np.all(np.isfinite(vectors))
            and np.all(np.isfinite(residuals))
        ):
            raise HamiltonianError("eigenpair arrays must contain only finite values")
        if np.any(residuals < 0.0):
            raise HamiltonianError("eigenpair residuals must be non-negative")

        if isinstance(self.orthogonality_residual, (bool, np.bool_)):
            raise HamiltonianError(
                "orthogonality residual must be finite and non-negative"
            )
        try:
            orthogonality_residual = float(self.orthogonality_residual)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HamiltonianError(
                "orthogonality residual must be finite and non-negative"
            ) from exc
        if not math.isfinite(orthogonality_residual) or orthogonality_residual < 0.0:
            raise HamiltonianError(
                "orthogonality residual must be finite and non-negative"
            )
        if np.any(values[1:] < values[:-1]):
            raise HamiltonianError("eigenvalues must be sorted in ascending algebraic order")
        if not isinstance(self.method, str) or not self.method.strip():
            raise HamiltonianError("eigensolver method must be a non-empty string")
        if not isinstance(self.generalized, (bool, np.bool_)):
            raise HamiltonianError("generalized must be a boolean")
        if not isinstance(self.warnings, (tuple, list)) or any(
            not isinstance(warning, str) for warning in self.warnings
        ):
            raise HamiltonianError("eigensolver warnings must be a sequence of strings")
        warnings = tuple(self.warnings)

        values.setflags(write=False)
        vectors.setflags(write=False)
        residuals.setflags(write=False)
        object.__setattr__(self, "eigenvalues", values)
        object.__setattr__(self, "eigenvectors", vectors)
        object.__setattr__(self, "residuals", residuals)
        object.__setattr__(self, "orthogonality_residual", orthogonality_residual)
        object.__setattr__(self, "generalized", bool(self.generalized))
        object.__setattr__(self, "warnings", warnings)


class Hamiltonian:
    """Composable sparse matrix model with optional non-orthogonal overlap.

    Args:
        dimension: Number of basis states.
        terms: Optional iterable of matrix contributions.
        overlap: Optional positive-definite basis-overlap matrix S.
        name: Human-readable model label.

    The assembled operator is ``H = sum(coefficient_i * matrix_i)``.  The
    overlap matrix is not added to H; it defines the generalized eigenproblem.
    """

    def __init__(
        self,
        dimension: int,
        terms: Iterable[HamiltonianTerm] = (),
        *,
        overlap: ArrayLike | sparse.spmatrix | None = None,
        name: str = "",
    ) -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer)) or dimension < 1:
            raise HamiltonianError("dimension must be a positive integer")
        if not isinstance(name, str):
            raise HamiltonianError("name must be a string")
        self._dimension = int(dimension)
        self.name = name.strip()
        self._terms: list[HamiltonianTerm] = []
        self._overlap = None if overlap is None else _matrix_to_csr(overlap, "overlap matrix")
        if self._overlap is not None and self._overlap.shape != (self._dimension, self._dimension):
            raise HamiltonianError("overlap matrix dimension does not match Hamiltonian dimension")
        for term in terms:
            self.add_term(term)

    @classmethod
    def from_matrix(
        cls,
        matrix: ArrayLike | sparse.spmatrix,
        *,
        name: str = "",
        term_name: str = "H",
        overlap: ArrayLike | sparse.spmatrix | None = None,
    ) -> "Hamiltonian":
        """Wrap an existing matrix as a one-term Hamiltonian."""
        stored = _matrix_to_csr(matrix, "Hamiltonian matrix")
        model = cls(stored.shape[0], name=name, overlap=overlap)
        model.add_term(HamiltonianTerm(term_name, stored))
        return model

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def terms(self) -> tuple[HamiltonianTerm, ...]:
        return tuple(self._terms)

    @property
    def overlap(self) -> sparse.csr_matrix | None:
        """Return a defensive copy of S, or None for an orthonormal basis."""
        return None if self._overlap is None else self._overlap.copy()

    @property
    def generalized(self) -> bool:
        return self._overlap is not None

    def add_term(self, term: HamiltonianTerm) -> "Hamiltonian":
        """Add a term in place and return this model for fluent construction."""
        if not isinstance(term, HamiltonianTerm):
            raise TypeError("term must be a HamiltonianTerm")
        if term.dimension != self._dimension:
            raise HamiltonianError(
                f"term '{term.name}' has dimension {term.dimension}; expected {self._dimension}"
            )
        # Copy through the public property, isolating this model from later edits.
        self._terms.append(HamiltonianTerm(term.name, term.matrix, term.coefficient))
        return self

    def assemble(self, *, format: Literal["csr", "csc", "dense"] = "csr"):
        """Assemble H, using sparse arithmetic unless dense output is explicit."""
        matrix = sparse.csr_matrix((self._dimension, self._dimension), dtype=_COMPLEX)
        for term in self._terms:
            matrix = matrix + term.coefficient * term._matrix
        matrix = sparse.csr_matrix(matrix, dtype=_COMPLEX)
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        matrix.sort_indices()
        if not bool(np.all(np.isfinite(matrix.data))):
            raise HamiltonianError("assembled Hamiltonian contains non-finite values (possible overflow)")
        if format == "csr":
            return matrix
        if format == "csc":
            return matrix.tocsc()
        if format == "dense":
            return matrix.toarray()
        raise ValueError("format must be 'csr', 'csc', or 'dense'")

    def validate(
        self,
        *,
        require_hermitian: bool = True,
        tolerance: float = 1.0e-10,
        check_overlap_positive_definite: bool = False,
    ) -> HamiltonianValidation:
        """Check structure, finiteness, and optional Hermiticity.

        For overlap matrices with dimension <= 256, positive-definiteness is
        checked using a dense Hermitian eigensolve. The positivity threshold is
        relative to the overlap matrix's Frobenius norm, consistent with the
        dimensionless Hermiticity tolerance. Larger matrices are only checked
        for Hermiticity by default. Set
        ``check_overlap_positive_definite=True`` to estimate their smallest
        algebraic eigenvalue with a sparse eigensolver. This is a numerical
        check, not a formal proof; non-convergence is treated as a failed audit.
        """
        if isinstance(tolerance, (bool, np.bool_)) or not isinstance(tolerance, Real):
            raise ValueError("tolerance must be a real number, not a boolean")
        tolerance = float(tolerance)
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("tolerance must be finite and non-negative")
        if not isinstance(require_hermitian, (bool, np.bool_)):
            raise ValueError("require_hermitian must be a boolean")
        if not isinstance(check_overlap_positive_definite, (bool, np.bool_)):
            raise ValueError("check_overlap_positive_definite must be a boolean")
        matrix = self.assemble()
        residual = _relative_hermiticity_residual(matrix)
        errors: list[str] = []
        warnings: list[str] = []
        if require_hermitian and residual > tolerance:
            errors.append(
                f"Hamiltonian is not Hermitian within tolerance: residual={residual:.6g}"
            )

        overlap_residual: float | None = None
        overlap_minimum: float | None = None
        if self._overlap is not None:
            overlap_residual = _relative_hermiticity_residual(self._overlap)
            if overlap_residual > tolerance:
                errors.append(
                    "overlap matrix is not Hermitian within tolerance: "
                    f"residual={overlap_residual:.6g}"
                )
            else:
                # Work with a unit-scaled matrix so the positivity decision is
                # invariant under a uniform rescaling of the basis metric.
                overlap_data = self._overlap.data
                overlap_scale = (
                    float(
                        max(
                            np.max(np.abs(overlap_data.real)),
                            np.max(np.abs(overlap_data.imag)),
                        )
                    )
                    if overlap_data.size
                    else 0.0
                )
                scaled_overlap = (
                    self._overlap
                    if overlap_scale == 0.0
                    else self._overlap / overlap_scale
                )
                scaled_overlap_norm = float(sparse_norm(scaled_overlap, ord="fro"))
                relative_threshold = tolerance * scaled_overlap_norm

                if self._dimension <= _DENSE_OVERLAP_CHECK_LIMIT:
                    eigenvalues = linalg.eigvalsh(
                        scaled_overlap.toarray(), check_finite=False
                    )
                    minimum_scaled = float(eigenvalues[0])
                    overlap_minimum = float(minimum_scaled * overlap_scale)
                    if not math.isfinite(minimum_scaled) or not math.isfinite(overlap_minimum):
                        errors.append(
                            "overlap positive-definiteness check returned a non-finite "
                            "minimum eigenvalue"
                        )
                    elif minimum_scaled <= relative_threshold:
                        errors.append(
                            "overlap matrix is not positive definite within relative "
                            "tolerance: "
                            f"minimum_eigenvalue={overlap_minimum:.6g}, "
                            f"relative_threshold={relative_threshold:.6g}"
                        )
                elif check_overlap_positive_definite:
                    if scaled_overlap_norm == 0.0:
                        overlap_minimum = 0.0
                        errors.append(
                            "overlap matrix is not positive definite: the matrix is zero"
                        )
                    else:
                        try:
                            estimates = eigsh(
                                scaled_overlap,
                                k=1,
                                which="SA",
                                return_eigenvectors=False,
                                tol=0.0,
                            )
                            minimum_scaled = float(estimates[0])
                        except (ArpackNoConvergence, ValueError, RuntimeError) as exc:
                            errors.append(
                                "overlap positive-definiteness could not be established by "
                                f"sparse eigenvalue estimation ({type(exc).__name__})"
                            )
                        else:
                            overlap_minimum = float(minimum_scaled * overlap_scale)
                            if not math.isfinite(minimum_scaled) or not math.isfinite(overlap_minimum):
                                errors.append(
                                    "overlap positive-definiteness check returned a non-finite "
                                    "minimum eigenvalue estimate"
                                )
                            elif minimum_scaled <= relative_threshold:
                                errors.append(
                                    "overlap matrix is not positive definite within relative "
                                    "tolerance: "
                                    f"minimum_eigenvalue_estimate={overlap_minimum:.6g}, "
                                    f"relative_threshold={relative_threshold:.6g}"
                                )
                            else:
                                warnings.append(
                                    "overlap positive-definiteness passed a sparse smallest-eigenvalue "
                                    "check; this is a numerical estimate, not a formal proof"
                                )
                else:
                    warnings.append(
                        "overlap positive-definiteness was not established by structural validation"
                    )

        return HamiltonianValidation(
            valid=not errors,
            dimension=self._dimension,
            term_count=len(self._terms),
            nonzero_count=int(matrix.nnz),
            hermiticity_residual=residual,
            overlap_hermiticity_residual=overlap_residual,
            overlap_min_eigenvalue=overlap_minimum,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    def eigenpairs(
        self,
        k: int = 6,
        *,
        which: Literal["SA", "LA", "SM", "LM"] = "SA",
        sigma: float | None = None,
        tolerance: float = 1.0e-10,
        max_iterations: int | None = None,
        dense_limit: int = _DENSE_EIGENSOLVE_LIMIT,
    ) -> EigenResult:
        """Compute selected eigenpairs for a Hermitian (generalized) problem.

        For systems where ``k < dimension - 1``, ARPACK's sparse ``eigsh`` is
        used.  Small systems or requests for nearly all eigenpairs use a dense
        Hermitian solve, but automatic dense fallback is capped by ``dense_limit``
        to prevent accidental memory blowups.  Eigenvalues are returned in
        ascending algebraic order and residuals are relative to the scale of
        ``H v`` and ``E S v``.
        """
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not (1 <= k <= self._dimension):
            raise ValueError("k must be an integer between 1 and the Hamiltonian dimension")
        if not isinstance(which, str) or which not in {"SA", "LA", "SM", "LM"}:
            raise ValueError("which must be one of 'SA', 'LA', 'SM', or 'LM'")
        if sigma is not None:
            if isinstance(sigma, (bool, np.bool_)) or not isinstance(sigma, Real):
                raise ValueError("sigma must be a finite real number when supplied")
            sigma = float(sigma)
            if not math.isfinite(sigma):
                raise ValueError("sigma must be finite when supplied")
        if isinstance(tolerance, (bool, np.bool_)) or not isinstance(tolerance, Real):
            raise ValueError("tolerance must be a real number, not a boolean")
        tolerance = float(tolerance)
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tolerance must be finite and strictly positive")
        if max_iterations is not None and (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, (int, np.integer))
            or max_iterations < 1
        ):
            raise ValueError("max_iterations must be a positive integer or None")
        if isinstance(dense_limit, bool) or not isinstance(dense_limit, (int, np.integer)) or dense_limit < 1:
            raise ValueError("dense_limit must be a positive integer")

        audit = self.validate(
            require_hermitian=True,
            check_overlap_positive_definite=True,
        )
        if not audit.valid:
            raise HamiltonianError("cannot solve invalid Hamiltonian: " + "; ".join(audit.errors))

        h_matrix = self.assemble(format="csr")
        s_matrix = self._overlap
        dimension = self._dimension
        use_dense = dimension <= int(dense_limit) and (dimension <= 2 or k >= dimension - 1)

        if use_dense:
            h_dense = h_matrix.toarray()
            if s_matrix is None:
                values, vectors = linalg.eigh(h_dense, check_finite=False)
            else:
                values, vectors = linalg.eigh(
                    h_dense,
                    s_matrix.toarray(),
                    check_finite=False,
                )
            if sigma is not None:
                selected = np.argsort(np.abs(values - float(sigma)))[:k]
            elif which == "SA":
                selected = np.arange(k)
            elif which == "LA":
                selected = np.arange(dimension - k, dimension)
            elif which == "SM":
                selected = np.argsort(np.abs(values))[:k]
            else:  # LM
                selected = np.argsort(np.abs(values))[-k:]
            values = np.asarray(values[selected], dtype=np.float64)
            vectors = np.asarray(vectors[:, selected], dtype=np.complex128)
            method = "dense_eigh"
        else:
            if k >= dimension - 1:
                raise HamiltonianError(
                    f"requesting {k} of {dimension} eigenpairs requires dense fallback, "
                    f"but dimension exceeds dense_limit={dense_limit}; request fewer eigenpairs"
                )
            if sigma is None:
                values, vectors = eigsh(
                    h_matrix,
                    k=int(k),
                    M=s_matrix,
                    which=which,
                    tol=tolerance,
                    maxiter=max_iterations,
                )
                method = "sparse_eigsh"
            else:
                values, vectors = eigsh(
                    h_matrix,
                    k=int(k),
                    M=s_matrix,
                    sigma=float(sigma),
                    which="LM",
                    tol=tolerance,
                    maxiter=max_iterations,
                )
                method = "sparse_eigsh_shift_invert"

        # Normalize ordering independently of backend-specific ARPACK return order.
        order = np.argsort(np.asarray(values).real)
        values = np.asarray(values, dtype=np.float64)[order]
        vectors = np.asarray(vectors, dtype=np.complex128)[:, order]
        if not bool(np.all(np.isfinite(values))) or not bool(np.all(np.isfinite(vectors))):
            raise HamiltonianError("eigensolver returned non-finite eigenpairs")

        s_apply = sparse.identity(dimension, dtype=_COMPLEX, format="csr") if s_matrix is None else s_matrix
        hv = h_matrix @ vectors
        sv = s_apply @ vectors
        residuals = np.empty(values.size, dtype=np.float64)
        for index, value in enumerate(values):
            residuals[index] = _relative_generalized_residual(
                np.asarray(hv[:, index], dtype=np.complex128),
                float(value),
                np.asarray(sv[:, index], dtype=np.complex128),
            )
        gram = vectors.conj().T @ sv
        identity = np.eye(values.size, dtype=np.complex128)
        orthogonality_residual = float(
            np.linalg.norm(gram - identity, ord="fro") / max(1.0, math.sqrt(values.size))
        )

        return EigenResult(
            eigenvalues=values,
            eigenvectors=vectors,
            residuals=residuals,
            orthogonality_residual=orthogonality_residual,
            method=method,
            generalized=self.generalized,
            warnings=audit.warnings,
        )
