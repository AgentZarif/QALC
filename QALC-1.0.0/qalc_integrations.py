"""External-model interoperability for QALC.

The first adapters target Wannier90 real-space Hamiltonian files and finite
Kwant systems. Optional upstream packages are not imported at module import
time; the Kwant adapter uses the documented system matrix method by duck typing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from qalc_hamiltonian import Hamiltonian, HamiltonianError, HamiltonianValidation


class IntegrationError(ValueError):
    """Raised when an external model cannot be imported without ambiguity."""


@dataclass(frozen=True)
class ImportedHamiltonian:
    """A QALC Hamiltonian, provenance, validation, and typed auxiliary arrays."""

    hamiltonian: Hamiltonian
    metadata: dict[str, Any]
    validation: HamiltonianValidation
    auxiliary_arrays: dict[str, NDArray[Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.hamiltonian, Hamiltonian):
            raise TypeError("hamiltonian must be a QALC Hamiltonian")
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary")
        if not isinstance(self.auxiliary_arrays, Mapping):
            raise TypeError("auxiliary_arrays must be a mapping")
        clean: dict[str, NDArray[Any]] = {}
        for name, value in self.auxiliary_arrays.items():
            if not isinstance(name, str) or not re.fullmatch(
                r"[a-z][a-z0-9_]{0,63}", name
            ):
                raise IntegrationError(
                    "auxiliary array names must match [a-z][a-z0-9_]{0,63}"
                )
            try:
                array = np.asarray(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise IntegrationError(
                    f"auxiliary array {name!r} could not be converted to NumPy"
                ) from exc
            if array.ndim < 1 or array.ndim > 5 or any(
                dimension < 1 for dimension in array.shape
            ):
                raise IntegrationError(
                    f"auxiliary array {name!r} must have between 1 and 5 non-empty dimensions"
                )
            if array.dtype.kind not in "iufc":
                raise IntegrationError(
                    f"auxiliary array {name!r} must have a real or complex numeric dtype"
                )
            if not np.all(np.isfinite(array)):
                raise IntegrationError(
                    f"auxiliary array {name!r} must contain only finite values"
                )
            frozen = np.array(array, copy=True)
            frozen.setflags(write=False)
            clean[name] = frozen
        object.__setattr__(self, "auxiliary_arrays", clean)


def _wannier90_wsvec_phase_weights(
    r_vectors: NDArray[np.int64],
    degeneracies: NDArray[np.int64],
    shifts: NDArray[np.int64] | None,
    shift_counts: NDArray[np.int64] | None,
    k_point: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Vectorized Wigner-Seitz phase averages for every (R,m,n) element."""
    if shifts is None or shift_counts is None:
        raise IntegrationError("WS-vector interpolation is missing its padded shift data")
    shift_angles = np.einsum(
        "rmnsd,d->rmns",
        shifts,
        k_point,
        optimize=True,
    )
    r_angles = (r_vectors @ k_point)[:, None, None, None]
    phases = np.exp(2.0j * np.pi * (r_angles + shift_angles))
    valid = (
        np.arange(shifts.shape[3], dtype=np.int64)[None, None, None, :]
        < shift_counts[..., None]
    )
    phase_sums = np.sum(np.where(valid, phases, 0.0), axis=-1)
    averages = phase_sums / shift_counts
    return np.asarray(
        averages / degeneracies[:, None, None],
        dtype=np.complex128,
    )


@dataclass(frozen=True)
class Wannier90HR:
    """Parsed Wannier90 real-space Hamiltonian in a Wannier basis.

    The stored blocks represent H_mn(R) as written in seedname_hr.dat.
    Bloch matrices use reduced reciprocal coordinates and the convention

        H(k) = sum_R exp(+2 pi i k.R) H(R) / ndegen(R).

    The parser does not infer lattice vectors, orbital centres, spin labels,
    or finite-sample boundary conditions; those are not encoded by hr.dat.
    """

    num_wann: int
    r_vectors: NDArray[np.int64]
    degeneracies: NDArray[np.int64]
    hopping_matrices: NDArray[np.complex128]
    source_path: str | None = None
    wsvec_shifts: tuple[tuple[tuple[int, int, int], ...], ...] | None = None
    ws_distance_enabled: bool | None = None
    wsvec_already_applied: bool = False
    wsvec_source_path: str | None = None
    wsvec_supplied: bool = False
    _wsvec_shift_array: NDArray[np.int64] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _wsvec_shift_counts: NDArray[np.int64] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if isinstance(self.num_wann, (bool, np.bool_)) or not isinstance(
            self.num_wann, (int, np.integer)
        ) or int(self.num_wann) < 1:
            raise IntegrationError("num_wann must be a positive integer")

        raw_r = np.asarray(self.r_vectors)
        raw_degeneracies = np.asarray(self.degeneracies)
        if not np.issubdtype(raw_r.dtype, np.integer):
            raise IntegrationError("R vectors must contain integer lattice coordinates")
        if not np.issubdtype(raw_degeneracies.dtype, np.integer):
            raise IntegrationError("degeneracies must be integers")

        r_vectors = np.asarray(raw_r, dtype=np.int64)
        degeneracies = np.asarray(raw_degeneracies, dtype=np.int64)
        matrices = np.asarray(self.hopping_matrices, dtype=np.complex128)
        n_wann = int(self.num_wann)

        if r_vectors.ndim != 2 or r_vectors.shape[1] != 3 or r_vectors.shape[0] < 1:
            raise IntegrationError("R vectors must have shape (nrpts, 3)")
        nrpts = int(r_vectors.shape[0])
        if degeneracies.shape != (nrpts,):
            raise IntegrationError("one degeneracy weight is required for each R vector")
        if np.any(degeneracies <= 0):
            raise IntegrationError("all Wigner-Seitz degeneracy weights must be positive")
        if matrices.shape != (nrpts, n_wann, n_wann):
            raise IntegrationError(
                "hopping matrices must have shape (nrpts, num_wann, num_wann)"
            )
        if not np.all(np.isfinite(matrices.real)) or not np.all(np.isfinite(matrices.imag)):
            raise IntegrationError("hopping matrices must contain only finite values")
        if len({tuple(int(x) for x in row) for row in r_vectors}) != nrpts:
            raise IntegrationError("R vectors must be unique")
        if not isinstance(self.wsvec_already_applied, (bool, np.bool_)):
            raise IntegrationError("wsvec_already_applied must be boolean")
        if not isinstance(self.wsvec_supplied, (bool, np.bool_)):
            raise IntegrationError("wsvec_supplied must be boolean")
        if self.ws_distance_enabled is not None and not isinstance(
            self.ws_distance_enabled, (bool, np.bool_)
        ):
            raise IntegrationError("ws_distance_enabled must be boolean or None")
        clean_wsvec = None
        padded_wsvec = None
        wsvec_counts = None
        if self.wsvec_shifts is not None:
            if self.wsvec_already_applied:
                raise IntegrationError(
                    "WS-vector shifts cannot be attached when they are already applied"
                )
            if not isinstance(self.wsvec_shifts, (tuple, list)):
                raise IntegrationError("wsvec_shifts must be a sequence of shift groups")
            if len(self.wsvec_shifts) != nrpts * n_wann * n_wann:
                raise IntegrationError(
                    "wsvec_shifts must contain one shift group for every (R,m,n) matrix element"
                )
            groups: list[tuple[tuple[int, int, int], ...]] = []
            for group_index, group in enumerate(self.wsvec_shifts):
                if not isinstance(group, (tuple, list)) or len(group) < 1:
                    raise IntegrationError(
                        f"WS-vector shift group {group_index} must be a non-empty sequence"
                    )
                clean_group: list[tuple[int, int, int]] = []
                for shift in group:
                    if not isinstance(shift, (tuple, list, np.ndarray)):
                        raise IntegrationError("each WS-vector shift must be an integer 3-vector")
                    if len(shift) != 3 or any(
                        isinstance(value, (bool, np.bool_))
                        or not isinstance(value, (int, np.integer))
                        for value in shift
                    ):
                        raise IntegrationError("each WS-vector shift must be an integer 3-vector")
                    clean_group.append(tuple(int(value) for value in shift))
                groups.append(tuple(clean_group))
            clean_wsvec = tuple(groups)
            max_shift_count = max(len(group) for group in clean_wsvec)
            padded_flat = np.zeros(
                (len(clean_wsvec), max_shift_count, 3),
                dtype=np.int64,
            )
            counts_flat = np.empty(len(clean_wsvec), dtype=np.int64)
            for group_index, group in enumerate(clean_wsvec):
                counts_flat[group_index] = len(group)
                padded_flat[group_index, : len(group), :] = group
            padded_wsvec = padded_flat.reshape(
                nrpts,
                n_wann,
                n_wann,
                max_shift_count,
                3,
            )
            wsvec_counts = counts_flat.reshape(nrpts, n_wann, n_wann)

        r_vectors = r_vectors.copy()
        degeneracies = degeneracies.copy()
        matrices = matrices.copy()
        r_vectors.setflags(write=False)
        degeneracies.setflags(write=False)
        matrices.setflags(write=False)

        object.__setattr__(self, "num_wann", n_wann)
        object.__setattr__(self, "r_vectors", r_vectors)
        object.__setattr__(self, "degeneracies", degeneracies)
        object.__setattr__(self, "hopping_matrices", matrices)
        if self.source_path is not None:
            object.__setattr__(self, "source_path", str(self.source_path))
        object.__setattr__(self, "wsvec_shifts", clean_wsvec)
        if padded_wsvec is not None and wsvec_counts is not None:
            padded_wsvec.setflags(write=False)
            wsvec_counts.setflags(write=False)
        object.__setattr__(self, "_wsvec_shift_array", padded_wsvec)
        object.__setattr__(self, "_wsvec_shift_counts", wsvec_counts)
        if self.ws_distance_enabled is not None:
            object.__setattr__(self, "ws_distance_enabled", bool(self.ws_distance_enabled))
        object.__setattr__(self, "wsvec_already_applied", bool(self.wsvec_already_applied))
        object.__setattr__(self, "wsvec_supplied", bool(self.wsvec_supplied))
        if self.wsvec_source_path is not None:
            object.__setattr__(self, "wsvec_source_path", str(self.wsvec_source_path))

    @property
    def nrpts(self) -> int:
        """Number of Wigner-Seitz lattice vectors in the file."""
        return int(self.r_vectors.shape[0])

    def bloch_hamiltonian(self, k_point: Any) -> NDArray[np.complex128]:
        """Evaluate H(k) at one reduced reciprocal-coordinate 3-vector."""
        raw_k = np.asarray(k_point)
        if np.iscomplexobj(raw_k):
            raise IntegrationError("k_point must be real-valued")
        try:
            k = np.asarray(raw_k, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise IntegrationError("k_point must be a finite three-component vector") from exc
        if k.shape != (3,) or not np.all(np.isfinite(k)):
            raise IntegrationError("k_point must be a finite three-component vector")

        if self.wsvec_shifts is None:
            phases = np.exp(2.0j * np.pi * (self.r_vectors @ k))
            weights = phases / self.degeneracies
            matrix = np.einsum(
                "r,rij->ij",
                weights,
                self.hopping_matrices,
                optimize=True,
            )
        else:
            # Each (R,m,n) has its own short translation list. A padded,
            # read-only array lets the phase average run in NumPy rather than
            # executing one Python loop per matrix element at every k-point.
            phase_weights = _wannier90_wsvec_phase_weights(
                self.r_vectors,
                self.degeneracies,
                self._wsvec_shift_array,
                self._wsvec_shift_counts,
                k,
            )
            matrix = np.einsum(
                "rij,rij->ij",
                phase_weights,
                self.hopping_matrices,
                optimize=True,
            )
        if not np.all(np.isfinite(matrix.real)) or not np.all(np.isfinite(matrix.imag)):
            raise IntegrationError("Bloch Hamiltonian contains non-finite values")
        return np.asarray(matrix, dtype=np.complex128)

    def to_qalc(
        self,
        k_point: Any,
        *,
        name: str | None = None,
        hermiticity_tolerance: float = 1.0e-9,
    ) -> ImportedHamiltonian:
        """Wrap one Bloch Hamiltonian in QALC after a Hermiticity audit."""
        if not math.isfinite(float(hermiticity_tolerance)) or hermiticity_tolerance < 0.0:
            raise IntegrationError("hermiticity_tolerance must be finite and non-negative")
        matrix = self.bloch_hamiltonian(k_point)
        k = np.asarray(k_point, dtype=np.float64)
        model_name = name or "Wannier90 Bloch Hamiltonian"
        source_snapshot = {
            "format": "qalc-wannier90-hr",
            "version": 1,
            "status": "serialized",
            "num_wann": self.num_wann,
            "nrpts": self.nrpts,
            "r_vectors_array": "wannier90_hr_r_vectors",
            "degeneracies_array": "wannier90_hr_degeneracies",
            "hopping_matrices_array": "wannier90_hr_hopping_matrices",
            "wsvec_shift_vectors_array": (
                "wannier90_hr_wsvec_shift_vectors"
                if self._wsvec_shift_array is not None else None
            ),
            "wsvec_shift_counts_array": (
                "wannier90_hr_wsvec_shift_counts"
                if self._wsvec_shift_counts is not None else None
            ),
            "ws_distance_enabled": self.ws_distance_enabled,
            "wsvec_already_applied": self.wsvec_already_applied,
            "wsvec_file_supplied": self.wsvec_supplied,
            "wsvec_source_path": self.wsvec_source_path,
            "source_path": self.source_path,
            "fourier_convention": (
                "per-(R,m,n) average over exp(+2 pi i k.(R+T)) / "
                "(ndegen(R) * number_of_WS_shifts)" if self.wsvec_shifts is not None
                else "sum_R exp(+2 pi i k.R) H(R) / ndegen(R)"
            ),
        }
        source_arrays = {
            "wannier90_hr_r_vectors": self.r_vectors,
            "wannier90_hr_degeneracies": self.degeneracies,
            "wannier90_hr_hopping_matrices": self.hopping_matrices,
        }
        if self._wsvec_shift_array is not None and self._wsvec_shift_counts is not None:
            source_arrays["wannier90_hr_wsvec_shift_vectors"] = self._wsvec_shift_array
            source_arrays["wannier90_hr_wsvec_shift_counts"] = self._wsvec_shift_counts

        metadata = {
            "provider": "Wannier90",
            "source_path": self.source_path,
            "source_format": "seedname_hr.dat",
            "source_model_snapshot": source_snapshot,
            "num_wann": self.num_wann,
            "nrpts": self.nrpts,
            "k_point_reduced": [float(x) for x in k],
            "bloch_convention": (
                "per-(R,m,n) average over exp(+2 pi i k.(R+T)) / "
                "(ndegen(R) * number_of_WS_shifts)" if self.wsvec_shifts is not None
                else "sum_R exp(+2 pi i k.R) H(R) / ndegen(R)"
            ),
            "ws_distance_enabled": self.ws_distance_enabled,
            "wsvec_file_supplied": self.wsvec_supplied,
            "wsvec_file_used": (
                self.wsvec_shifts is not None or self.wsvec_already_applied
            ),
            "wsvec_source_path": self.wsvec_source_path,
            "wsvec_already_applied": self.wsvec_already_applied,
            "energy_unit": "eV",
            "basis": "Wannier functions; orbital labels and centres not inferred",
        }
        return _wrap_external_matrix(
            matrix,
            name=model_name,
            metadata=metadata,
            tolerance=float(hermiticity_tolerance),
            auxiliary_arrays=source_arrays,
        )



@dataclass(frozen=True)
class Wannier90TB:
    """Parsed combined Wannier90 TB file: Hamiltonian, lattice, and position operator."""

    hamiltonian: Wannier90HR
    lattice_vectors_angstrom: NDArray[np.float64]
    position_matrices_angstrom: NDArray[np.complex128]
    source_path: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.hamiltonian, Wannier90HR):
            raise TypeError("hamiltonian must be a Wannier90HR instance")
        lattice = np.asarray(self.lattice_vectors_angstrom, dtype=np.float64)
        positions = np.asarray(self.position_matrices_angstrom, dtype=np.complex128)
        if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
            raise IntegrationError("Wannier90 lattice vectors must be a finite 3x3 matrix")
        if np.linalg.matrix_rank(lattice) != 3:
            raise IntegrationError("Wannier90 lattice vectors must be linearly independent")
        expected = (
            self.hamiltonian.nrpts, 3,
            self.hamiltonian.num_wann, self.hamiltonian.num_wann,
        )
        if positions.shape != expected:
            raise IntegrationError(
                f"position matrices must have shape {expected}, got {positions.shape}"
            )
        if not np.all(np.isfinite(positions.real)) or not np.all(np.isfinite(positions.imag)):
            raise IntegrationError("position matrices must contain only finite values")
        lattice = lattice.copy()
        positions = positions.copy()
        lattice.setflags(write=False)
        positions.setflags(write=False)
        object.__setattr__(self, "lattice_vectors_angstrom", lattice)
        object.__setattr__(self, "position_matrices_angstrom", positions)
        if self.source_path is not None:
            object.__setattr__(self, "source_path", str(self.source_path))

    def wannier_centers_cart_angstrom(self) -> NDArray[np.float64]:
        """Return Wannier centres inferred from the convention-II onsite AA block.

        This follows WannierBerri's default seedname_tb.dat convention-II to
        convention-I conversion. Centres are the real diagonal elements of
        the R=0 position block after its Wigner-Seitz degeneracy weight.
        """
        zero_indices = np.flatnonzero(
            np.all(self.hamiltonian.r_vectors == 0, axis=1)
        )
        if zero_indices.size != 1:
            raise IntegrationError(
                "convention-II to convention-I conversion requires exactly one R=0 block"
            )
        ir0 = int(zero_indices[0])
        onsite = (
            self.position_matrices_angstrom[ir0]
            / float(self.hamiltonian.degeneracies[ir0])
        )
        centers = np.diagonal(onsite, axis1=1, axis2=2).T.real.copy()
        if centers.shape != (self.hamiltonian.num_wann, 3) or not np.all(
            np.isfinite(centers)
        ):
            raise IntegrationError("inferred Wannier centres must be finite Cartesian 3-vectors")
        centers.setflags(write=False)
        return centers

    def position_operator_bloch(
        self,
        k_point: Any,
        *,
        hermitian: bool = True,
        convention_ii_to_i: bool = False,
    ) -> NDArray[np.complex128]:
        """Return the Cartesian Bloch position matrices at one reduced k.

        By default, each Cartesian matrix is projected onto its Hermitian
        part, matching WannierBerri's AA interpolation convention.
        Set hermitian=False to obtain the direct Fourier sum of the
        real-space values stored in the Wannier90 TB file. Set
        convention_ii_to_i=True to subtract the inferred Wannier centres
        from the onsite diagonal, matching WannierBerri's default gauge
        conversion for a combined Wannier90 TB file.
        """
        if not isinstance(hermitian, (bool, np.bool_)):
            raise IntegrationError("hermitian must be boolean")
        if not isinstance(convention_ii_to_i, (bool, np.bool_)):
            raise IntegrationError("convention_ii_to_i must be boolean")
        raw_k = np.asarray(k_point)
        if np.iscomplexobj(raw_k):
            raise IntegrationError("k_point must be real-valued")
        try:
            k = np.asarray(raw_k, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise IntegrationError("k_point must be a finite three-component vector") from exc
        if k.shape != (3,) or not np.all(np.isfinite(k)):
            raise IntegrationError("k_point must be a finite three-component vector")
        if self.hamiltonian.wsvec_shifts is None:
            phases = np.exp(2.0j * np.pi * (self.hamiltonian.r_vectors @ k))
            weights = phases / self.hamiltonian.degeneracies
            result = np.einsum(
                "r,raij->aij",
                weights,
                self.position_matrices_angstrom,
                optimize=True,
            )
        else:
            phase_weights = _wannier90_wsvec_phase_weights(
                self.hamiltonian.r_vectors,
                self.hamiltonian.degeneracies,
                self.hamiltonian._wsvec_shift_array,
                self.hamiltonian._wsvec_shift_counts,
                k,
            )
            result = np.einsum(
                "rij,raij->aij",
                phase_weights,
                self.position_matrices_angstrom,
                optimize=True,
            )
        if convention_ii_to_i:
            centers = self.wannier_centers_cart_angstrom()
            diagonal = np.arange(self.hamiltonian.num_wann)
            result = result.copy()
            for axis in range(3):
                result[axis, diagonal, diagonal] -= centers[:, axis]
        if not np.all(np.isfinite(result.real)) or not np.all(np.isfinite(result.imag)):
            raise IntegrationError("Bloch position operator contains non-finite values")
        if hermitian:
            result = 0.5 * (result + result.swapaxes(-1, -2).conj())
        return np.asarray(result, dtype=np.complex128)

    def to_qalc(
        self,
        k_point: Any,
        *,
        name: str | None = None,
        hermiticity_tolerance: float = 1.0e-9,
    ) -> ImportedHamiltonian:
        """Import one Bloch Hamiltonian and retain geometry/position arrays."""
        imported = self.hamiltonian.to_qalc(
            k_point,
            name=name or "Wannier90 TB Bloch Hamiltonian",
            hermiticity_tolerance=hermiticity_tolerance,
        )
        metadata = dict(imported.metadata)
        metadata.update({
            "source_format": "seedname_tb.dat",
            "source_path": self.source_path or self.hamiltonian.source_path,
            "lattice_vectors_cartesian_angstrom": self.lattice_vectors_angstrom.tolist(),
            "position_operator": {
                "auxiliary_array": "position_operator_real_space_angstrom",
                "r_vectors_auxiliary_array": "position_operator_r_vectors",
                "wsvec_shifts_auxiliary_array": (
                    "position_operator_wsvec_shifts"
                    if self.hamiltonian.wsvec_shifts is not None else None
                ),
                "wsvec_shift_counts_auxiliary_array": (
                    "position_operator_wsvec_shift_counts"
                    if self.hamiltonian.wsvec_shifts is not None else None
                ),
                "meaning": "<m,0|r_alpha|n,R>",
                "cartesian_components": ["x", "y", "z"],
                "length_unit": "Angstrom",
                "fourier_convention": (
                    "per-(R,m,n) average over exp(+2 pi i k.(R+T)) / "
                    "(ndegen(R) * number_of_WS_shifts)"
                    if self.hamiltonian.wsvec_shifts is not None
                    else "sum_R exp(+2 pi i k.R) r_alpha(R) / ndegen(R)"
                ),
                "source_convention": "Wannier90 convention II",
                "convention_ii_to_i_conversion": (
                    "available through position_operator_bloch(convention_ii_to_i=True); "
                    "stored source arrays remain in convention II"
                ),
                "bloch_hermitian_projection": (
                    "enabled by default in position_operator_bloch; "
                    "pass hermitian=False for the raw Fourier sum"
                ),
                "array_shape": list(self.position_matrices_angstrom.shape),
            },
        })
        auxiliary = dict(imported.auxiliary_arrays)
        auxiliary["position_operator_real_space_angstrom"] = self.position_matrices_angstrom
        auxiliary["position_operator_r_vectors"] = self.hamiltonian.r_vectors
        if self.hamiltonian.wsvec_shifts is not None:
            auxiliary["position_operator_wsvec_shifts"] = (
                self.hamiltonian._wsvec_shift_array
            )
            auxiliary["position_operator_wsvec_shift_counts"] = (
                self.hamiltonian._wsvec_shift_counts
            )
        return ImportedHamiltonian(
            hamiltonian=imported.hamiltonian,
            metadata=metadata,
            validation=imported.validation,
            auxiliary_arrays=auxiliary,
        )


def _wrap_external_matrix(
    matrix: Any,
    *,
    name: str,
    metadata: Mapping[str, Any],
    tolerance: float,
    overlap: Any = None,
    auxiliary_arrays: Mapping[str, Any] | None = None,
) -> ImportedHamiltonian:
    """Convert a dense/sparse matrix to QALC and require a valid Hermitian model."""
    try:
        model = Hamiltonian.from_matrix(
            matrix,
            name=name,
            term_name="imported Hamiltonian",
            overlap=overlap,
        )
        report = model.validate(require_hermitian=True, tolerance=tolerance)
    except (HamiltonianError, TypeError, ValueError, OverflowError) as exc:
        raise IntegrationError(f"external Hamiltonian could not be imported: {exc}") from exc
    if not report.valid:
        raise IntegrationError(
            "external Hamiltonian failed the Hermiticity audit: "
            + "; ".join(report.errors)
        )
    try:
        clean_metadata = json.loads(json.dumps(dict(metadata), allow_nan=False))
    except (TypeError, ValueError, OverflowError) as exc:
        raise IntegrationError("import metadata must be finite JSON-compatible data") from exc
    return ImportedHamiltonian(
        hamiltonian=model,
        metadata=clean_metadata,
        validation=report,
        auxiliary_arrays={} if auxiliary_arrays is None else dict(auxiliary_arrays),
    )


def from_external_matrix(
    matrix: Any,
    *,
    provider: str,
    name: str = "Imported external Hamiltonian",
    metadata: Mapping[str, Any] | None = None,
    overlap: Any = None,
    hermiticity_tolerance: float = 1.0e-10,
) -> ImportedHamiltonian:
    """Import an arbitrary finite H (and optional overlap S) from another tool.

    The caller must identify the source provider. Units, basis ordering,
    geometry, boundary conditions and model parameters are never inferred:
    explicit values belong in metadata. If omitted, the returned metadata
    states that the corresponding information was not supplied.
    """
    if not isinstance(provider, str) or not provider.strip():
        raise IntegrationError("provider must be a non-empty string")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise IntegrationError("metadata must be a mapping or None")
    try:
        tolerance = float(hermiticity_tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise IntegrationError(
            "hermiticity_tolerance must be finite and non-negative"
        ) from exc
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise IntegrationError(
            "hermiticity_tolerance must be finite and non-negative"
        )

    import_metadata: dict[str, Any] = {
        "provider": provider.strip(),
        "energy_unit": "not supplied; QALC performs no unit conversion",
        "basis_order": "not supplied by the generic matrix adapter",
        "geometry": "not supplied",
        "boundary_conditions": "not supplied",
        "parameters": {},
    }
    if metadata is not None:
        if "provider" in metadata and metadata["provider"] != provider.strip():
            raise IntegrationError(
                "metadata provider conflicts with the provider argument"
            )
        import_metadata.update(dict(metadata))
    import_metadata["provider"] = provider.strip()

    return _wrap_external_matrix(
        matrix,
        name=name,
        metadata=import_metadata,
        tolerance=tolerance,
        overlap=overlap,
    )


def parse_wannier90_hr(
    text: str,
    *,
    source_path: str | None = None,
    max_records: int = 5_000_000,
) -> Wannier90HR:
    """Parse the standard Wannier90 seedname_hr.dat text format.

    The first non-empty line is the creation comment; the next two lines give
    num_wann and nrpts. The following integer block contains nrpts degeneracy
    weights. The remaining records must contain R1 R2 R3 m n Re(H) Im(H).
    Every (R, m, n) record must occur exactly once.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    lines = [
        (line_number, line.strip())
        for line_number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]
    if len(lines) < 3:
        raise IntegrationError("Wannier90 hr.dat is missing its header")

    def parse_single_integer(index: int, label: str) -> int:
        line_number, line = lines[index]
        tokens = line.split()
        if len(tokens) != 1:
            raise IntegrationError(
                f"line {line_number}: expected one integer for {label}"
            )
        try:
            value = int(tokens[0])
        except ValueError as exc:
            raise IntegrationError(
                f"line {line_number}: invalid integer for {label}"
            ) from exc
        if value < 1:
            raise IntegrationError(f"line {line_number}: {label} must be positive")
        return value

    num_wann = parse_single_integer(1, "num_wann")
    nrpts = parse_single_integer(2, "nrpts")
    if isinstance(max_records, (bool, np.bool_)) or not isinstance(max_records, (int, np.integer)) or max_records < 1:
        raise IntegrationError("max_records must be a positive integer")
    expected_records = nrpts * num_wann * num_wann
    if expected_records > int(max_records):
        raise IntegrationError(
            f"file requests {expected_records} matrix records, exceeding max_records={max_records}; "
            "raise the limit deliberately only when sufficient memory is available"
        )

    degeneracy_values: list[int] = []
    cursor = 3
    while len(degeneracy_values) < nrpts:
        if cursor >= len(lines):
            raise IntegrationError("Wannier90 hr.dat ended inside the degeneracy block")
        line_number, line = lines[cursor]
        cursor += 1
        for token in line.split():
            try:
                value = int(token)
            except ValueError as exc:
                raise IntegrationError(
                    f"line {line_number}: degeneracy weights must be integers"
                ) from exc
            if value <= 0:
                raise IntegrationError(
                    f"line {line_number}: degeneracy weights must be positive"
                )
            degeneracy_values.append(value)
            if len(degeneracy_values) > nrpts:
                raise IntegrationError("degeneracy block contains more than nrpts values")

    r_vectors: list[tuple[int, int, int]] = []
    r_index: dict[tuple[int, int, int], int] = {}
    hopping_matrices = np.zeros(
        (nrpts, num_wann, num_wann),
        dtype=np.complex128,
    )
    seen = np.zeros((nrpts, num_wann, num_wann), dtype=bool)
    record_count = 0

    for line_number, line in lines[cursor:]:
        tokens = line.split()
        if len(tokens) != 7:
            raise IntegrationError(
                f"line {line_number}: expected 7 columns in a Hamiltonian record"
            )
        try:
            rx, ry, rz, m, n = (int(token) for token in tokens[:5])
            real_part = float(tokens[5])
            imag_part = float(tokens[6])
        except ValueError as exc:
            raise IntegrationError(
                f"line {line_number}: malformed Hamiltonian record"
            ) from exc
        if not math.isfinite(real_part) or not math.isfinite(imag_part):
            raise IntegrationError(
                f"line {line_number}: Hamiltonian matrix elements must be finite"
            )
        if not (1 <= m <= num_wann and 1 <= n <= num_wann):
            raise IntegrationError(
                f"line {line_number}: Wannier indices m,n must lie in 1..num_wann"
            )

        r_key = (rx, ry, rz)
        if r_key not in r_index:
            if len(r_vectors) >= nrpts:
                raise IntegrationError(
                    f"line {line_number}: found more distinct R vectors than nrpts"
                )
            r_index[r_key] = len(r_vectors)
            r_vectors.append(r_key)
        block_index = r_index[r_key]
        row, column = m - 1, n - 1
        if seen[block_index, row, column]:
            raise IntegrationError(
                f"line {line_number}: duplicate matrix element for R={r_key}, m={m}, n={n}"
            )
        seen[block_index, row, column] = True
        hopping_matrices[block_index, row, column] = complex(real_part, imag_part)
        record_count += 1

    if record_count != expected_records or not np.all(seen):
        missing = int(seen.size - np.count_nonzero(seen))
        raise IntegrationError(
            f"incomplete Hamiltonian records: expected {expected_records}, "
            f"found {record_count}, missing {missing}"
        )
    if len(r_vectors) != nrpts:
        raise IntegrationError(
            f"R-vector count mismatch: header says {nrpts}, records contain {len(r_vectors)}"
        )

    return Wannier90HR(
        num_wann=num_wann,
        r_vectors=np.asarray(r_vectors, dtype=np.int64),
        degeneracies=np.asarray(degeneracy_values, dtype=np.int64),
        hopping_matrices=hopping_matrices,
        source_path=source_path,
    )


def parse_wannier90_wsvec(
    text: str,
    hamiltonian: Wannier90HR,
    *,
    source_path: str | None = None,
    max_shifts_per_element: int = 8,
    max_total_shifts: int = 1_000_000,
    max_file_bytes: int = 256 * 1024 * 1024,
) -> Wannier90HR:
    """Attach Wannier90 per-matrix-element WS translations to an HR model.

    The file lists the superlattice translations T for each (R,m,n). For
    ordinary, non-expanded HR files, each matrix element is Fourier
    transformed using the average over R+T and the weight
    ndegen(R)*number_of_translations. If the header says
    write_ndegen_applied=.true., Wannier90 has already expanded and weighted
    the HR file, so this reader records the flag but does not apply shifts twice.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(hamiltonian, Wannier90HR):
        raise TypeError("hamiltonian must be a Wannier90HR instance")
    if (
        isinstance(max_shifts_per_element, (bool, np.bool_))
        or not isinstance(max_shifts_per_element, (int, np.integer))
        or max_shifts_per_element < 1
    ):
        raise IntegrationError("max_shifts_per_element must be a positive integer")
    if (
        isinstance(max_total_shifts, (bool, np.bool_))
        or not isinstance(max_total_shifts, (int, np.integer))
        or max_total_shifts < 1
    ):
        raise IntegrationError("max_total_shifts must be a positive integer")
    if (
        isinstance(max_file_bytes, (bool, np.bool_))
        or not isinstance(max_file_bytes, (int, np.integer))
        or max_file_bytes < 1
    ):
        raise IntegrationError("max_file_bytes must be a positive integer")
    try:
        encoded_size = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise IntegrationError("wsvec text must be valid UTF-8 content") from exc
    if encoded_size > int(max_file_bytes):
        raise IntegrationError(
            f"wsvec input is {encoded_size} bytes, exceeding "
            f"max_file_bytes={max_file_bytes}"
        )
    element_count = hamiltonian.nrpts * hamiltonian.num_wann * hamiltonian.num_wann
    if element_count > int(max_total_shifts):
        raise IntegrationError(
            f"HR model has {element_count} matrix elements, exceeding "
            f"max_total_shifts={max_total_shifts}; raise the limit deliberately "
            "only when adequate memory is available"
        )

    lines = [
        (line_number, line.strip())
        for line_number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]
    if not lines:
        raise IntegrationError("Wannier90 wsvec file is empty")
    header_line_number, header = lines[0]
    use_match = re.search(
        r"use_ws_distance\s*=\s*\.(true|false)\.",
        header,
        flags=re.IGNORECASE,
    )
    if use_match is None:
        raise IntegrationError(
            f"line {header_line_number}: wsvec header must declare use_ws_distance"
        )
    use_ws_distance = use_match.group(1).lower() == "true"
    already_applied = bool(
        re.search(
            r"write_ndegen_applied\s*=\s*\.true\.",
            header,
            flags=re.IGNORECASE,
        )
    )
    if already_applied:
        if not np.all(hamiltonian.degeneracies == 1):
            raise IntegrationError(
                "wsvec declares write_ndegen_applied=true but HR degeneracies are not all 1"
            )
        # By specification the wsvec R list no longer matches the expanded HR
        # list in this mode. Its shifts are informational and must not be applied.
        return Wannier90HR(
            num_wann=hamiltonian.num_wann,
            r_vectors=hamiltonian.r_vectors,
            degeneracies=hamiltonian.degeneracies,
            hopping_matrices=hamiltonian.hopping_matrices,
            source_path=hamiltonian.source_path,
            ws_distance_enabled=use_ws_distance,
            wsvec_already_applied=True,
            wsvec_source_path=source_path,
            wsvec_supplied=True,
        )

    expected_keys = {
        (int(r[0]), int(r[1]), int(r[2]), m + 1, n + 1)
        for r in hamiltonian.r_vectors
        for m in range(hamiltonian.num_wann)
        for n in range(hamiltonian.num_wann)
    }
    shifts_by_key: dict[tuple[int, int, int, int, int], tuple[tuple[int, int, int], ...]] = {}
    total_shifts = 0
    cursor = 1
    while cursor < len(lines):
        line_number, record_line = lines[cursor]
        cursor += 1
        tokens = record_line.split()
        if len(tokens) != 5:
            raise IntegrationError(
                f"line {line_number}: expected R1 R2 R3 m n in wsvec record"
            )
        try:
            rx, ry, rz, m, n = (int(token) for token in tokens)
        except ValueError as exc:
            raise IntegrationError(
                f"line {line_number}: wsvec record indices must be integers"
            ) from exc
        key = (rx, ry, rz, m, n)
        if key not in expected_keys:
            raise IntegrationError(
                f"line {line_number}: wsvec record {key} does not match an HR matrix element"
            )
        if key in shifts_by_key:
            raise IntegrationError(
                f"line {line_number}: duplicate wsvec record for R={key[:3]}, m={m}, n={n}"
            )
        if cursor >= len(lines):
            raise IntegrationError(
                f"line {line_number}: wsvec file ended before its shift count"
            )
        count_line_number, count_line = lines[cursor]
        cursor += 1
        count_tokens = count_line.split()
        if len(count_tokens) != 1:
            raise IntegrationError(
                f"line {count_line_number}: expected one integer WS shift count"
            )
        try:
            count = int(count_tokens[0])
        except ValueError as exc:
            raise IntegrationError(
                f"line {count_line_number}: invalid WS shift count"
            ) from exc
        if count < 1 or count > int(max_shifts_per_element):
            raise IntegrationError(
                f"line {count_line_number}: WS shift count must lie in "
                f"1..{max_shifts_per_element}"
            )
        total_shifts += count
        if total_shifts > int(max_total_shifts):
            raise IntegrationError(
                f"line {count_line_number}: total WS shifts exceed "
                f"max_total_shifts={max_total_shifts}; raise the limit deliberately "
                "only when adequate memory is available"
            )
        shifts: list[tuple[int, int, int]] = []
        for _ in range(count):
            if cursor >= len(lines):
                raise IntegrationError(
                    f"line {count_line_number}: wsvec file ended inside a shift list"
                )
            shift_line_number, shift_line = lines[cursor]
            cursor += 1
            shift_tokens = shift_line.split()
            if len(shift_tokens) != 3:
                raise IntegrationError(
                    f"line {shift_line_number}: expected three integer shift components"
                )
            try:
                shift = tuple(int(token) for token in shift_tokens)
            except ValueError as exc:
                raise IntegrationError(
                    f"line {shift_line_number}: WS shift components must be integers"
                ) from exc
            shifts.append(shift)
        shifts_by_key[key] = tuple(shifts)

    missing = expected_keys - set(shifts_by_key)
    if missing:
        first_missing = sorted(missing)[0]
        raise IntegrationError(
            f"wsvec file is incomplete: missing {len(missing)} matrix-element records; "
            f"first missing key is {first_missing}"
        )
    if not use_ws_distance:
        for key, shifts in shifts_by_key.items():
            if shifts != ((0, 0, 0),):
                raise IntegrationError(
                    f"wsvec header disables WS distance but record {key} contains nonzero/multiple shifts"
                )

    ordered_shifts = tuple(
        shifts_by_key[
            (int(r[0]), int(r[1]), int(r[2]), m + 1, n + 1)
        ]
        for r in hamiltonian.r_vectors
        for m in range(hamiltonian.num_wann)
        for n in range(hamiltonian.num_wann)
    )
    return Wannier90HR(
        num_wann=hamiltonian.num_wann,
        r_vectors=hamiltonian.r_vectors,
        degeneracies=hamiltonian.degeneracies,
        hopping_matrices=hamiltonian.hopping_matrices,
        source_path=hamiltonian.source_path,
        wsvec_shifts=ordered_shifts if use_ws_distance else None,
        ws_distance_enabled=use_ws_distance,
        wsvec_source_path=source_path,
        wsvec_supplied=True,
    )


def read_wannier90_wsvec(
    path: str | Path,
    hamiltonian: Wannier90HR,
    *,
    max_shifts_per_element: int = 8,
    max_total_shifts: int = 1_000_000,
    max_file_bytes: int = 256 * 1024 * 1024,
) -> Wannier90HR:
    """Read a seedname_wsvec.dat file and attach its translations to an HR model."""
    if (
        isinstance(max_file_bytes, (bool, np.bool_))
        or not isinstance(max_file_bytes, (int, np.integer))
        or max_file_bytes < 1
    ):
        raise IntegrationError("max_file_bytes must be a positive integer")
    source = Path(path)
    try:
        with source.open("rb") as handle:
            content_bytes = handle.read(int(max_file_bytes) + 1)
    except OSError as exc:
        raise IntegrationError(f"could not read Wannier90 wsvec file {source}: {exc}") from exc
    if len(content_bytes) > int(max_file_bytes):
        raise IntegrationError(
            f"Wannier90 wsvec file {source} exceeds max_file_bytes={max_file_bytes}"
        )
    try:
        content = content_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise IntegrationError(
            f"Wannier90 wsvec file {source} is not valid UTF-8: {exc}"
        ) from exc
    return parse_wannier90_wsvec(
        content,
        hamiltonian,
        source_path=str(source),
        max_shifts_per_element=max_shifts_per_element,
        max_total_shifts=max_total_shifts,
        max_file_bytes=max_file_bytes,
    )


def read_wannier90_hr(
    path: str | Path,
    *,
    wsvec_path: str | Path | None = None,
    max_records: int = 5_000_000,
    max_total_ws_shifts: int = 1_000_000,
    max_wsvec_file_bytes: int = 256 * 1024 * 1024,
) -> Wannier90HR:
    """Read a Wannier90 HR file, optionally applying a paired wsvec file."""
    source = Path(path)
    try:
        content = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise IntegrationError(f"could not read Wannier90 file {source}: {exc}") from exc
    model = parse_wannier90_hr(
        content,
        source_path=str(source),
        max_records=max_records,
    )
    if wsvec_path is None:
        return model
    return read_wannier90_wsvec(
        wsvec_path,
        model,
        max_total_shifts=max_total_ws_shifts,
        max_file_bytes=max_wsvec_file_bytes,
    )



def parse_wannier90_tb(
    text: str,
    *,
    source_path: str | None = None,
    max_records: int = 5_000_000,
    max_file_bytes: int = 256 * 1024 * 1024,
) -> Wannier90TB:
    """Parse the combined seedname_tb.dat file written by Wannier90."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if (
        isinstance(max_records, (bool, np.bool_))
        or not isinstance(max_records, (int, np.integer))
        or max_records < 1
    ):
        raise IntegrationError("max_records must be a positive integer")
    if (
        isinstance(max_file_bytes, (bool, np.bool_))
        or not isinstance(max_file_bytes, (int, np.integer))
        or max_file_bytes < 1
    ):
        raise IntegrationError("max_file_bytes must be a positive integer")
    try:
        byte_count = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise IntegrationError("Wannier90 TB text must be valid UTF-8") from exc
    if byte_count > int(max_file_bytes):
        raise IntegrationError(
            f"Wannier90 TB input is {byte_count} bytes, exceeding max_file_bytes={max_file_bytes}"
        )

    lines = [
        (line_number, line.strip())
        for line_number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]
    if len(lines) < 7:
        raise IntegrationError("Wannier90 tb.dat is missing its header or dimensions")

    def line_tokens(cursor: int, label: str) -> tuple[int, list[str]]:
        if cursor >= len(lines):
            raise IntegrationError(f"Wannier90 tb.dat ended while reading {label}")
        line_number, line = lines[cursor]
        return line_number, line.split()

    def scalar_integer(cursor: int, label: str) -> tuple[int, int]:
        line_number, tokens = line_tokens(cursor, label)
        if len(tokens) != 1:
            raise IntegrationError(f"line {line_number}: expected one integer for {label}")
        try:
            value = int(tokens[0])
        except ValueError as exc:
            raise IntegrationError(f"line {line_number}: invalid integer for {label}") from exc
        if value < 1:
            raise IntegrationError(f"line {line_number}: {label} must be positive")
        return value, cursor + 1

    def real_values(tokens: list[str], line_number: int, label: str) -> list[float]:
        try:
            values = [
                float(token.replace("D", "E").replace("d", "e"))
                for token in tokens
            ]
        except ValueError as exc:
            raise IntegrationError(f"line {line_number}: malformed {label} values") from exc
        if not all(math.isfinite(value) for value in values):
            raise IntegrationError(f"line {line_number}: {label} values must be finite")
        return values

    lattice_rows: list[list[float]] = []
    cursor = 1  # First non-empty line is the date/time header.
    for axis in range(3):
        line_number, tokens = line_tokens(cursor, f"lattice vector {axis + 1}")
        values = real_values(tokens, line_number, "lattice-vector")
        if len(values) != 3:
            raise IntegrationError(
                f"line {line_number}: each Cartesian lattice vector must have three values"
            )
        lattice_rows.append(values)
        cursor += 1
    lattice = np.asarray(lattice_rows, dtype=np.float64)
    if np.linalg.matrix_rank(lattice) != 3:
        raise IntegrationError("Wannier90 TB lattice vectors must be linearly independent")

    num_wann, cursor = scalar_integer(cursor, "num_wann")
    nrpts, cursor = scalar_integer(cursor, "nrpts")
    expected_records = nrpts * num_wann * num_wann
    if expected_records > int(max_records):
        raise IntegrationError(
            f"file requests {expected_records} matrix records, exceeding max_records={max_records}; "
            "raise the limit deliberately only when sufficient memory is available"
        )

    degeneracies: list[int] = []
    while len(degeneracies) < nrpts:
        line_number, tokens = line_tokens(cursor, "degeneracy block")
        cursor += 1
        try:
            values = [int(token) for token in tokens]
        except ValueError as exc:
            raise IntegrationError(
                f"line {line_number}: degeneracy weights must be integers"
            ) from exc
        if any(value <= 0 for value in values):
            raise IntegrationError(
                f"line {line_number}: degeneracy weights must be positive"
            )
        degeneracies.extend(values)
        if len(degeneracies) > nrpts:
            raise IntegrationError("degeneracy block contains more than nrpts values")

    def parse_r_vector(label: str) -> tuple[tuple[int, int, int], int]:
        nonlocal cursor
        line_number, tokens = line_tokens(cursor, label)
        cursor += 1
        if len(tokens) != 3:
            raise IntegrationError(
                f"line {line_number}: {label} must contain exactly three integer coordinates"
            )
        try:
            vector = tuple(int(token) for token in tokens)
        except ValueError as exc:
            raise IntegrationError(f"line {line_number}: malformed {label}") from exc
        return vector, line_number

    hopping = np.zeros((nrpts, num_wann, num_wann), dtype=np.complex128)
    r_vectors: list[tuple[int, int, int]] = []
    seen_r: set[tuple[int, int, int]] = set()
    for ir in range(nrpts):
        r_vector, r_line = parse_r_vector("Hamiltonian R vector")
        if r_vector in seen_r:
            raise IntegrationError(f"line {r_line}: duplicate Hamiltonian R vector {r_vector}")
        seen_r.add(r_vector)
        r_vectors.append(r_vector)
        seen = np.zeros((num_wann, num_wann), dtype=bool)
        for _ in range(num_wann * num_wann):
            line_number, tokens = line_tokens(cursor, "Hamiltonian matrix block")
            cursor += 1
            if len(tokens) != 4:
                raise IntegrationError(
                    f"line {line_number}: expected m n Re(H) Im(H) in TB Hamiltonian block"
                )
            try:
                row, column = int(tokens[0]), int(tokens[1])
            except ValueError as exc:
                raise IntegrationError(
                    f"line {line_number}: Hamiltonian Wannier indices must be integers"
                ) from exc
            if not (1 <= row <= num_wann and 1 <= column <= num_wann):
                raise IntegrationError(
                    f"line {line_number}: Wannier indices must lie in 1..num_wann"
                )
            values = real_values(tokens[2:], line_number, "Hamiltonian matrix")
            if seen[row - 1, column - 1]:
                raise IntegrationError(
                    f"line {line_number}: duplicate Hamiltonian element at R={r_vector}"
                )
            seen[row - 1, column - 1] = True
            hopping[ir, row - 1, column - 1] = complex(values[0], values[1])

    positions = np.zeros(
        (nrpts, 3, num_wann, num_wann),
        dtype=np.complex128,
    )
    for ir in range(nrpts):
        r_vector, r_line = parse_r_vector("position-operator R vector")
        if r_vector != r_vectors[ir]:
            raise IntegrationError(
                f"line {r_line}: position R vector {r_vector} does not match "
                f"Hamiltonian R vector {r_vectors[ir]} at index {ir}"
            )
        seen = np.zeros((num_wann, num_wann), dtype=bool)
        for _ in range(num_wann * num_wann):
            line_number, tokens = line_tokens(cursor, "position-operator matrix block")
            cursor += 1
            if len(tokens) != 8:
                raise IntegrationError(
                    f"line {line_number}: expected m n and six position components"
                )
            try:
                row, column = int(tokens[0]), int(tokens[1])
            except ValueError as exc:
                raise IntegrationError(
                    f"line {line_number}: position Wannier indices must be integers"
                ) from exc
            if not (1 <= row <= num_wann and 1 <= column <= num_wann):
                raise IntegrationError(
                    f"line {line_number}: position indices must lie in 1..num_wann"
                )
            values = real_values(tokens[2:], line_number, "position-operator")
            if seen[row - 1, column - 1]:
                raise IntegrationError(
                    f"line {line_number}: duplicate position element at R={r_vector}"
                )
            seen[row - 1, column - 1] = True
            for axis in range(3):
                positions[ir, axis, row - 1, column - 1] = complex(
                    values[2 * axis], values[2 * axis + 1]
                )

    if cursor != len(lines):
        line_number, _ = lines[cursor]
        raise IntegrationError(
            f"line {line_number}: unexpected trailing data after position-operator blocks"
        )

    hr = Wannier90HR(
        num_wann=num_wann,
        r_vectors=np.asarray(r_vectors, dtype=np.int64),
        degeneracies=np.asarray(degeneracies, dtype=np.int64),
        hopping_matrices=hopping,
        source_path=source_path,
    )
    return Wannier90TB(
        hamiltonian=hr,
        lattice_vectors_angstrom=lattice,
        position_matrices_angstrom=positions,
        source_path=source_path,
    )


def read_wannier90_tb(
    path: str | Path,
    *,
    wsvec_path: str | Path | None = None,
    max_records: int = 5_000_000,
    max_file_bytes: int = 256 * 1024 * 1024,
    max_total_ws_shifts: int = 1_000_000,
    max_wsvec_file_bytes: int = 256 * 1024 * 1024,
) -> Wannier90TB:
    """Read a Wannier90 seedname_tb.dat file with a bounded byte read."""
    if (
        isinstance(max_file_bytes, (bool, np.bool_))
        or not isinstance(max_file_bytes, (int, np.integer))
        or max_file_bytes < 1
    ):
        raise IntegrationError("max_file_bytes must be a positive integer")
    source = Path(path)
    try:
        with source.open("rb") as handle:
            payload = handle.read(int(max_file_bytes) + 1)
    except OSError as exc:
        raise IntegrationError(f"could not read Wannier90 TB file {source}: {exc}") from exc
    if len(payload) > int(max_file_bytes):
        raise IntegrationError(
            f"Wannier90 TB file {source} exceeds max_file_bytes={max_file_bytes}"
        )
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise IntegrationError(
            f"Wannier90 TB file {source} is not valid UTF-8: {exc}"
        ) from exc
    model = parse_wannier90_tb(
        text,
        source_path=str(source),
        max_records=max_records,
        max_file_bytes=max_file_bytes,
    )
    if wsvec_path is None:
        return model
    corrected_hr = read_wannier90_wsvec(
        wsvec_path,
        model.hamiltonian,
        max_total_shifts=max_total_ws_shifts,
        max_file_bytes=max_wsvec_file_bytes,
    )
    return Wannier90TB(
        hamiltonian=corrected_hr,
        lattice_vectors_angstrom=model.lattice_vectors_angstrom,
        position_matrices_angstrom=model.position_matrices_angstrom,
        source_path=model.source_path,
    )


def _extract_pythtb_geometry(model: Any) -> dict[str, Any]:
    """Copy PythTB 2.x public lattice/basis descriptors into JSON metadata.

    These are descriptors of the source unit-cell model, not a serialization
    of hopping terms, finite cuts, or the original PythTB object.
    """
    def read_attribute(name: str) -> Any:
        try:
            return getattr(model, name)
        except AttributeError:
            return None
        except Exception as exc:
            raise IntegrationError(
                f"could not read PythTB public attribute {name!r}: {exc}"
            ) from exc

    geometry: dict[str, Any] = {
        "lattice_vectors_cartesian": None,
        "orbital_positions_reduced": None,
        "periodic_directions": None,
        "real_space_dimension": None,
        "reciprocal_space_dimension": None,
        "orbitals_per_unit_cell": None,
        "spinful": None,
        "spin_components": None,
    }

    for attribute, key in (
        ("dim_r", "real_space_dimension"),
        ("dim_k", "reciprocal_space_dimension"),
        ("norb", "orbitals_per_unit_cell"),
        ("nspin", "spin_components"),
    ):
        value = read_attribute(attribute)
        if value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise IntegrationError(
                f"PythTB {attribute} must be an integer when exposed"
            )
        if int(value) < 0 or (key == "orbitals_per_unit_cell" and int(value) < 1):
            raise IntegrationError(f"PythTB {attribute} has an invalid value")
        geometry[key] = int(value)

    spinful = read_attribute("spinful")
    if spinful is not None:
        if not isinstance(spinful, (bool, np.bool_)):
            raise IntegrationError("PythTB spinful must be boolean when exposed")
        geometry["spinful"] = bool(spinful)

    raw_lattice = read_attribute("lat_vecs")
    if raw_lattice is not None:
        try:
            lattice = np.asarray(raw_lattice, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise IntegrationError("PythTB lat_vecs must be a finite numeric matrix") from exc
        if (
            lattice.ndim != 2
            or lattice.shape[0] != lattice.shape[1]
            or not np.all(np.isfinite(lattice))
        ):
            raise IntegrationError("PythTB lat_vecs must be a finite square matrix")
        geometry["lattice_vectors_cartesian"] = lattice.tolist()
        if (
            geometry["real_space_dimension"] is not None
            and lattice.shape[0] != geometry["real_space_dimension"]
        ):
            raise IntegrationError("PythTB lat_vecs conflicts with dim_r")

    raw_orbitals = read_attribute("orb_vecs")
    if raw_orbitals is not None:
        try:
            orbitals = np.asarray(raw_orbitals, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise IntegrationError(
                "PythTB orb_vecs must be a finite numeric matrix"
            ) from exc
        if orbitals.ndim != 2 or not np.all(np.isfinite(orbitals)):
            raise IntegrationError(
                "PythTB orb_vecs must be a finite two-dimensional matrix"
            )
        geometry["orbital_positions_reduced"] = orbitals.tolist()
        if (
            geometry["real_space_dimension"] is not None
            and orbitals.shape[1] != geometry["real_space_dimension"]
        ):
            raise IntegrationError("PythTB orb_vecs conflicts with dim_r")
        if (
            geometry["orbitals_per_unit_cell"] is not None
            and orbitals.shape[0] != geometry["orbitals_per_unit_cell"]
        ):
            raise IntegrationError("PythTB orb_vecs conflicts with norb")

    raw_periodic = read_attribute("periodic_dirs")
    if raw_periodic is not None:
        try:
            periodic_values = list(raw_periodic)
        except TypeError as exc:
            raise IntegrationError(
                "PythTB periodic_dirs must be a sequence of integers"
            ) from exc
        periodic_dirs: list[int] = []
        for value in periodic_values:
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer)
            ):
                raise IntegrationError(
                    "PythTB periodic_dirs must contain only integer indices"
                )
            periodic_dirs.append(int(value))
        if len(set(periodic_dirs)) != len(periodic_dirs):
            raise IntegrationError("PythTB periodic_dirs must not contain duplicates")
        if geometry["real_space_dimension"] is not None and any(
            value < 0 or value >= geometry["real_space_dimension"]
            for value in periodic_dirs
        ):
            raise IntegrationError(
                "PythTB periodic_dirs contains an out-of-range index"
            )
        if (
            geometry["reciprocal_space_dimension"] is not None
            and len(periodic_dirs) != geometry["reciprocal_space_dimension"]
        ):
            raise IntegrationError("PythTB periodic_dirs conflicts with dim_k")
        geometry["periodic_directions"] = periodic_dirs

    if (
        geometry["spinful"] is not None
        and geometry["spin_components"] is not None
        and geometry["spin_components"] != (2 if geometry["spinful"] else 1)
    ):
        raise IntegrationError("PythTB spinful and nspin metadata are inconsistent")

    return geometry


def reconstruct_wannier90_hr(
    imported: ImportedHamiltonian,
    *,
    tolerance: float = 1.0e-10,
) -> Wannier90HR:
    """Reconstruct a real-space Wannier90 HR model from a QALC import bundle.

    The restored model can evaluate H(k) at new reduced-coordinate k-points.
    The returned object uses the saved real-space matrix elements and, when
    present, their per-element WSVEC translation data.
    """
    if not isinstance(imported, ImportedHamiltonian):
        raise TypeError("imported must be an ImportedHamiltonian")
    if imported.metadata.get("provider") != "Wannier90":
        raise IntegrationError("imported model provider must be Wannier90")
    try:
        threshold = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise IntegrationError("tolerance must be finite and non-negative") from exc
    if not math.isfinite(threshold) or threshold < 0.0:
        raise IntegrationError("tolerance must be finite and non-negative")

    snapshot = imported.metadata.get("source_model_snapshot")
    if (
        not isinstance(snapshot, Mapping)
        or snapshot.get("format") != "qalc-wannier90-hr"
        or snapshot.get("version") != 1
        or snapshot.get("status") != "serialized"
    ):
        raise IntegrationError(
            "this Wannier90 import does not contain a complete real-space HR snapshot"
        )
    try:
        num_wann = snapshot["num_wann"]
        nrpts = snapshot["nrpts"]
        if (
            isinstance(num_wann, bool)
            or not isinstance(num_wann, int)
            or num_wann < 1
            or isinstance(nrpts, bool)
            or not isinstance(nrpts, int)
            or nrpts < 1
        ):
            raise IntegrationError("Wannier90 snapshot dimensions must be positive integers")

        def required_array(key: str, *, ndim: int, shape: tuple[int, ...] | None = None):
            name = snapshot.get(key)
            if not isinstance(name, str) or name not in imported.auxiliary_arrays:
                raise IntegrationError(f"Wannier90 snapshot array {key!r} is missing")
            array = np.asarray(imported.auxiliary_arrays[name])
            if array.ndim != ndim or (shape is not None and array.shape != shape):
                raise IntegrationError(f"Wannier90 snapshot array {key!r} has an invalid shape")
            return array

        r_vectors = required_array(
            "r_vectors_array", ndim=2, shape=(nrpts, 3)
        )
        degeneracies = required_array(
            "degeneracies_array", ndim=1, shape=(nrpts,)
        )
        hopping_matrices = required_array(
            "hopping_matrices_array",
            ndim=3,
            shape=(nrpts, num_wann, num_wann),
        )
        if not np.issubdtype(r_vectors.dtype, np.integer):
            raise IntegrationError("Wannier90 snapshot R vectors must be integers")
        if not np.issubdtype(degeneracies.dtype, np.integer):
            raise IntegrationError("Wannier90 snapshot degeneracies must be integers")
        if not np.all(np.isfinite(hopping_matrices.real)) or not np.all(
            np.isfinite(hopping_matrices.imag)
        ):
            raise IntegrationError("Wannier90 snapshot hopping data must be finite")

        shift_vectors_key = snapshot.get("wsvec_shift_vectors_array")
        shift_counts_key = snapshot.get("wsvec_shift_counts_array")
        if (shift_vectors_key is None) != (shift_counts_key is None):
            raise IntegrationError("Wannier90 snapshot WSVEC vector/count arrays must be paired")
        wsvec_shifts = None
        if shift_vectors_key is not None:
            if not isinstance(shift_vectors_key, str) or not isinstance(
                shift_counts_key, str
            ):
                raise IntegrationError("Wannier90 snapshot WSVEC array names are invalid")
            if (
                shift_vectors_key not in imported.auxiliary_arrays
                or shift_counts_key not in imported.auxiliary_arrays
            ):
                raise IntegrationError("Wannier90 snapshot WSVEC arrays are missing")
            shift_vectors = np.asarray(imported.auxiliary_arrays[shift_vectors_key])
            shift_counts = np.asarray(imported.auxiliary_arrays[shift_counts_key])
            if (
                shift_vectors.ndim != 5
                or shift_vectors.shape[:3] != (nrpts, num_wann, num_wann)
                or shift_vectors.shape[4] != 3
                or shift_vectors.shape[3] < 1
                or shift_vectors.shape[3] > 8
                or shift_counts.shape != (nrpts, num_wann, num_wann)
                or not np.issubdtype(shift_vectors.dtype, np.integer)
                or not np.issubdtype(shift_counts.dtype, np.integer)
                or np.any(shift_counts < 1)
                or np.any(shift_counts > 8)
                or np.any(shift_counts > shift_vectors.shape[3])
            ):
                raise IntegrationError("Wannier90 snapshot WSVEC arrays have invalid shapes or counts")
            if sum(int(value) for value in shift_counts.flat) > 1_000_000:
                raise IntegrationError(
                    "Wannier90 snapshot WSVEC total shift count exceeds 1000000"
                )
            groups: list[tuple[tuple[int, int, int], ...]] = []
            for ir in range(nrpts):
                for m in range(num_wann):
                    for n in range(num_wann):
                        count = int(shift_counts[ir, m, n])
                        group = tuple(
                            tuple(int(value) for value in shift_vectors[ir, m, n, ishift])
                            for ishift in range(count)
                        )
                        groups.append(group)
            wsvec_shifts = tuple(groups)

        already_applied = snapshot.get("wsvec_already_applied", False)
        wsvec_supplied = snapshot.get("wsvec_file_supplied", False)
        ws_distance_enabled = snapshot.get("ws_distance_enabled")
        if not isinstance(already_applied, bool) or not isinstance(wsvec_supplied, bool):
            raise IntegrationError("Wannier90 WSVEC snapshot flags must be boolean")
        if ws_distance_enabled is not None and not isinstance(ws_distance_enabled, bool):
            raise IntegrationError("Wannier90 WS-distance snapshot flag must be boolean or None")
        if already_applied and wsvec_shifts is not None:
            raise IntegrationError("pre-applied Wannier90 WSVEC data must not include shift arrays")

        restored = Wannier90HR(
            num_wann=num_wann,
            r_vectors=r_vectors,
            degeneracies=degeneracies,
            hopping_matrices=hopping_matrices,
            source_path=snapshot.get("source_path"),
            wsvec_shifts=wsvec_shifts,
            ws_distance_enabled=ws_distance_enabled,
            wsvec_already_applied=already_applied,
            wsvec_source_path=snapshot.get("wsvec_source_path"),
            wsvec_supplied=wsvec_supplied,
        )
    except IntegrationError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise IntegrationError(f"invalid Wannier90 real-space snapshot: {exc}") from exc

    k_point = imported.metadata.get("k_point_reduced")
    try:
        if k_point is None:
            raise IntegrationError("Wannier90 import metadata does not record its selected k-point")
        reconstructed_matrix = restored.bloch_hamiltonian(k_point)
        stored_matrix = imported.hamiltonian.assemble(format="dense")
    except IntegrationError:
        raise
    except Exception as exc:
        raise IntegrationError(f"could not verify reconstructed Wannier90 HR model: {exc}") from exc
    if reconstructed_matrix.shape != stored_matrix.shape or not np.allclose(
        reconstructed_matrix,
        stored_matrix,
        rtol=threshold,
        atol=threshold,
    ):
        difference = (
            float(np.max(np.abs(reconstructed_matrix - stored_matrix)))
            if reconstructed_matrix.shape == stored_matrix.shape
            else math.inf
        )
        raise IntegrationError(
            "reconstructed Wannier90 HR model does not reproduce the imported matrix "
            f"(max_abs_difference={difference})"
        )
    return restored


def reconstruct_wannier90_tb(
    imported: ImportedHamiltonian,
    *,
    tolerance: float = 1.0e-10,
) -> Wannier90TB:
    """Reconstruct a combined Wannier90 TB model, including position operators."""
    if not isinstance(imported, ImportedHamiltonian):
        raise TypeError("imported must be an ImportedHamiltonian")
    if imported.metadata.get("source_format") != "seedname_tb.dat":
        raise IntegrationError("imported model source_format must be seedname_tb.dat")
    hamiltonian = reconstruct_wannier90_hr(imported, tolerance=tolerance)
    try:
        lattice_raw = imported.metadata["lattice_vectors_cartesian_angstrom"]
        lattice = np.asarray(lattice_raw, dtype=np.float64)
        positions = np.asarray(
            imported.auxiliary_arrays["position_operator_real_space_angstrom"],
            dtype=np.complex128,
        )
        position_r = np.asarray(
            imported.auxiliary_arrays["position_operator_r_vectors"]
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise IntegrationError(f"Wannier90 TB position/lattice snapshot is incomplete: {exc}") from exc

    if (
        lattice.shape != (3, 3)
        or not np.all(np.isfinite(lattice))
        or np.linalg.matrix_rank(lattice) != 3
    ):
        raise IntegrationError("Wannier90 TB lattice snapshot must be finite and invertible")
    if (
        not np.issubdtype(position_r.dtype, np.integer)
        or position_r.shape != hamiltonian.r_vectors.shape
        or not np.array_equal(position_r, hamiltonian.r_vectors)
    ):
        raise IntegrationError("Wannier90 TB position R vectors do not match the HR snapshot")
    expected_position_shape = (
        hamiltonian.nrpts, 3, hamiltonian.num_wann, hamiltonian.num_wann
    )
    if positions.shape != expected_position_shape or not (
        np.all(np.isfinite(positions.real)) and np.all(np.isfinite(positions.imag))
    ):
        raise IntegrationError(
            f"Wannier90 TB position array must have shape {expected_position_shape} and finite values"
        )

    if hamiltonian.wsvec_shifts is not None:
        try:
            saved_shifts = np.asarray(
                imported.auxiliary_arrays["position_operator_wsvec_shifts"],
                dtype=np.int64,
            )
            saved_counts = np.asarray(
                imported.auxiliary_arrays["position_operator_wsvec_shift_counts"],
                dtype=np.int64,
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise IntegrationError(f"Wannier90 TB position WSVEC arrays are missing: {exc}") from exc
        if (
            saved_shifts.shape != hamiltonian._wsvec_shift_array.shape
            or saved_counts.shape != hamiltonian._wsvec_shift_counts.shape
            or not np.array_equal(saved_shifts, hamiltonian._wsvec_shift_array)
            or not np.array_equal(saved_counts, hamiltonian._wsvec_shift_counts)
        ):
            raise IntegrationError("Wannier90 TB position WSVEC arrays do not match the HR snapshot")
    elif (
        "position_operator_wsvec_shifts" in imported.auxiliary_arrays
        or "position_operator_wsvec_shift_counts" in imported.auxiliary_arrays
    ):
        raise IntegrationError(
            "Wannier90 TB position WSVEC arrays are present without HR WSVEC translation data"
        )

    return Wannier90TB(
        hamiltonian=hamiltonian,
        lattice_vectors_angstrom=lattice,
        position_matrices_angstrom=positions,
        source_path=imported.metadata.get("source_path"),
    )


def _pythtb_parameter_descriptors(value: Any) -> list[dict[str, Any]]:
    """Return a JSON-safe summary of unresolved PythTB parameter providers."""
    if value is None:
        return []
    try:
        providers = list(value)
    except TypeError:
        return []
    summaries: list[dict[str, Any]] = []
    for provider in providers:
        if not isinstance(provider, Mapping):
            continue
        item: dict[str, Any] = {}
        for key in ("kind", "orbitals", "R", "names"):
            if key not in provider:
                continue
            raw = provider[key]
            if key == "names":
                try:
                    item[key] = [str(name) for name in raw]
                except TypeError:
                    item[key] = []
            elif key == "orbitals":
                if isinstance(raw, (tuple, list, np.ndarray)):
                    item[key] = [int(x) for x in raw]
                elif raw is not None:
                    item[key] = int(raw)
            elif key == "R":
                item[key] = [int(x) for x in raw]
            elif raw is not None:
                item[key] = str(raw)
        summaries.append(item)
    return summaries


def _snapshot_pythtb_source_model(
    model: Any,
    *,
    parameters: Mapping[str, float],
    geometry: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Capture numeric PythTB onsite/hopping data without serializing callables."""
    def unavailable(reason: str, **extra: Any):
        descriptor = {
            "format": "qalc-pythtb-tbmodel",
            "version": 1,
            "status": "matrix_only",
            "reason": reason,
        }
        descriptor.update(extra)
        return descriptor, {}

    try:
        providers = getattr(model, "parameters")
    except Exception:
        return unavailable("PythTB parameter-provider metadata is not exposed")

    source_model = model
    provider_summary = _pythtb_parameter_descriptors(providers)
    if provider_summary:
        materializer = getattr(model, "with_parameters", None)
        if not callable(materializer):
            return unavailable(
                "parameterized source model does not expose with_parameters",
                unresolved_parameters=provider_summary,
            )
        try:
            source_model = materializer(**dict(parameters))
            remaining = getattr(source_model, "parameters")
        except Exception as exc:
            return unavailable(
                f"could not materialize numeric source parameters: {exc}",
                unresolved_parameters=provider_summary,
            )
        unresolved = _pythtb_parameter_descriptors(remaining)
        if unresolved:
            return unavailable(
                "source model still has unresolved parameter providers",
                unresolved_parameters=unresolved,
            )

    try:
        onsite_raw = getattr(source_model, "onsite")
        hoppings_raw = getattr(source_model, "hoppings")
    except Exception as exc:
        return unavailable(f"numeric onsite/hopping data are not accessible: {exc}")

    position_diagonal = None
    try:
        position_diagonal = getattr(source_model, "assume_position_operator_diagonal")
    except AttributeError:
        pass
    except Exception as exc:
        return unavailable(f"could not read PythTB position-operator assumption: {exc}")
    if position_diagonal is not None and not isinstance(position_diagonal, (bool, np.bool_)):
        return unavailable("PythTB assume_position_operator_diagonal must be boolean")

    spinful = geometry.get("spinful")
    if spinful is None:
        spin_components = geometry.get("spin_components")
        if spin_components not in (1, 2):
            return unavailable("PythTB spin layout is not exposed")
        spinful = spin_components == 2
    if not isinstance(spinful, (bool, np.bool_)):
        return unavailable("PythTB spinful metadata is invalid")

    orbital_positions = geometry.get("orbital_positions_reduced")
    lattice_vectors = geometry.get("lattice_vectors_cartesian")
    periodic_dirs = geometry.get("periodic_directions")
    if orbital_positions is None or lattice_vectors is None or periodic_dirs is None:
        return unavailable("PythTB lattice, orbital positions, or periodic directions are missing")

    try:
        orbitals = np.asarray(orbital_positions, dtype=np.float64)
        lattice = np.asarray(lattice_vectors, dtype=np.float64)
        periodic = [int(value) for value in periodic_dirs]
        onsite = np.asarray(onsite_raw, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        return unavailable(f"PythTB source geometry or onsite data are not numeric: {exc}")

    if (
        orbitals.ndim != 2
        or lattice.ndim != 2
        or lattice.shape[0] != lattice.shape[1]
        or orbitals.shape[1] != lattice.shape[0]
        or not np.all(np.isfinite(orbitals))
        or not np.all(np.isfinite(lattice))
    ):
        return unavailable("PythTB source geometry has inconsistent dimensions")
    norb = int(orbitals.shape[0])
    dim_r = int(lattice.shape[0])
    dim_k = len(periodic)
    if any(axis < 0 or axis >= dim_r for axis in periodic) or len(set(periodic)) != dim_k:
        return unavailable("PythTB periodic-direction metadata is invalid")
    expected_onsite_shape = (norb, 2, 2) if spinful else (norb,)
    if onsite.shape != expected_onsite_shape or not (
        np.all(np.isfinite(onsite.real)) and np.all(np.isfinite(onsite.imag))
    ):
        return unavailable(
            f"PythTB onsite data have shape {onsite.shape}; expected {expected_onsite_shape}"
        )

    if not isinstance(hoppings_raw, (tuple, list)):
        return unavailable("PythTB hoppings property is not a sequence")
    amplitudes: list[Any] = []
    orbital_pairs: list[tuple[int, int]] = []
    lattice_vectors: list[list[int]] = []
    for index, hopping in enumerate(hoppings_raw):
        if not isinstance(hopping, Mapping):
            return unavailable(f"PythTB hopping {index} is not a mapping")
        try:
            i_raw = hopping["from_orbital"]
            j_raw = hopping["to_orbital"]
            amplitude_raw = hopping["amplitude"]
        except KeyError as exc:
            return unavailable(f"PythTB hopping {index} is missing {exc.args[0]}")
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            for value in (i_raw, j_raw)
        ):
            return unavailable(f"PythTB hopping {index} has non-integer orbital indices")
        i, j = int(i_raw), int(j_raw)
        if not (0 <= i < norb and 0 <= j < norb):
            return unavailable(f"PythTB hopping {index} has an out-of-range orbital index")
        try:
            amplitude = np.asarray(amplitude_raw, dtype=np.complex128)
        except (TypeError, ValueError, OverflowError) as exc:
            return unavailable(f"PythTB hopping {index} amplitude is not numeric: {exc}")
        expected_amplitude_shape = (2, 2) if spinful else ()
        if amplitude.shape != expected_amplitude_shape or not (
            np.all(np.isfinite(amplitude.real)) and np.all(np.isfinite(amplitude.imag))
        ):
            return unavailable(
                f"PythTB hopping {index} has unsupported amplitude shape {amplitude.shape}"
            )
        raw_vector = hopping.get("lattice_vector")
        if raw_vector is None:
            raw_vector = [0] * dim_r
        try:
            vector = np.asarray(raw_vector)
        except (TypeError, ValueError, OverflowError):
            return unavailable(f"PythTB hopping {index} has an invalid lattice vector")
        if (
            vector.shape != (dim_r,)
            or not np.issubdtype(vector.dtype, np.integer)
            or np.issubdtype(vector.dtype, np.bool_)
        ):
            return unavailable(
                f"PythTB hopping {index} lattice vector must contain {dim_r} integers"
            )
        open_directions = [axis for axis in range(dim_r) if axis not in periodic]
        if any(int(vector[axis]) != 0 for axis in open_directions):
            return unavailable(
                f"PythTB hopping {index} has a nonzero displacement along an open direction"
            )
        lattice_vectors.append([int(value) for value in vector])
        amplitudes.append(amplitude if spinful else complex(amplitude.item()))
        orbital_pairs.append((i, j))

    arrays: dict[str, NDArray[Any]] = {
        "pythtb_onsite_energies": np.asarray(onsite, dtype=np.complex128),
    }
    snapshot: dict[str, Any] = {
        "format": "qalc-pythtb-tbmodel",
        "version": 1,
        "status": "serialized",
        "spinful": bool(spinful),
        "orbital_count": norb,
        "periodic_dimension": dim_k,
        "real_space_dimension": dim_r,
        "hopping_count": len(orbital_pairs),
        "onsite_array": "pythtb_onsite_energies",
        "assume_position_operator_diagonal": position_diagonal,
        "parameter_materialization": (
            "numeric model after supplied scalar parameters; original symbolic/callable "
            "providers are not serialized"
        ),
    }
    if orbital_pairs:
        arrays["pythtb_hopping_amplitudes"] = np.stack(amplitudes).astype(
            np.complex128, copy=False
        )
        arrays["pythtb_hopping_orbitals"] = np.asarray(orbital_pairs, dtype=np.int64)
        snapshot["hopping_amplitudes_array"] = "pythtb_hopping_amplitudes"
        snapshot["hopping_orbitals_array"] = "pythtb_hopping_orbitals"
        arrays["pythtb_hopping_lattice_vectors"] = np.asarray(
            lattice_vectors, dtype=np.int64
        )
        snapshot["hopping_lattice_vectors_array"] = "pythtb_hopping_lattice_vectors"
    else:
        snapshot["hopping_amplitudes_array"] = None
        snapshot["hopping_orbitals_array"] = None
        snapshot["hopping_lattice_vectors_array"] = None
    return snapshot, arrays


def reconstruct_pythtb_model(
    imported: ImportedHamiltonian,
    *,
    tolerance: float = 1.0e-10,
):
    """Reconstruct and verify a numeric PythTB 2.x model from a QALC import.

    PythTB is imported only when called. The reconstructed object contains the
    materialized numeric model; source callables and symbolic expressions are
    intentionally not restored.
    """
    if not isinstance(imported, ImportedHamiltonian):
        raise TypeError("imported must be an ImportedHamiltonian")
    try:
        threshold = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise IntegrationError("tolerance must be finite and non-negative") from exc
    if not math.isfinite(threshold) or threshold < 0.0:
        raise IntegrationError("tolerance must be finite and non-negative")

    snapshot = imported.metadata.get("source_model_snapshot")
    if (
        not isinstance(snapshot, Mapping)
        or snapshot.get("format") != "qalc-pythtb-tbmodel"
        or snapshot.get("version") != 1
        or snapshot.get("status") != "serialized"
    ):
        raise IntegrationError(
            "this import does not contain a complete numeric PythTB source-model snapshot"
        )
    geometry = imported.metadata.get("source_geometry")
    if not isinstance(geometry, Mapping):
        raise IntegrationError("PythTB source geometry is missing from import metadata")
    try:
        from pythtb import Lattice, TBModel
    except ImportError as exc:
        raise IntegrationError(
            "reconstructing a PythTB source model requires the optional pythtb package"
        ) from exc

    try:
        lattice = Lattice(
            lat_vecs=geometry["lattice_vectors_cartesian"],
            orb_vecs=geometry["orbital_positions_reduced"],
            periodic_dirs=geometry["periodic_directions"],
        )
        model = TBModel(lattice=lattice, spinful=bool(snapshot["spinful"]))
        position_diagonal = snapshot.get("assume_position_operator_diagonal")
        if position_diagonal is not None:
            if not isinstance(position_diagonal, bool):
                raise IntegrationError(
                    "PythTB position-operator assumption flag must be boolean or None"
                )
            model.assume_position_operator_diagonal = position_diagonal
        onsite = np.asarray(
            imported.auxiliary_arrays[snapshot["onsite_array"]],
            dtype=np.complex128,
        )
        model.set_onsite(onsite, mode="set")

        hopping_count = int(snapshot["hopping_count"])
        if hopping_count:
            amplitudes = np.asarray(
                imported.auxiliary_arrays[snapshot["hopping_amplitudes_array"]],
                dtype=np.complex128,
            )
            orbital_pairs = np.asarray(
                imported.auxiliary_arrays[snapshot["hopping_orbitals_array"]],
                dtype=np.int64,
            )
            dim_k = int(snapshot["periodic_dimension"])
            dim_r = int(snapshot["real_space_dimension"])
            vectors = np.asarray(
                imported.auxiliary_arrays[snapshot["hopping_lattice_vectors_array"]],
                dtype=np.int64,
            )
            if orbital_pairs.shape != (hopping_count, 2):
                raise IntegrationError("PythTB hopping-orbital array has an invalid shape")
            expected_amplitude_shape = (
                (hopping_count, 2, 2) if snapshot["spinful"] else (hopping_count,)
            )
            if amplitudes.shape != expected_amplitude_shape:
                raise IntegrationError("PythTB hopping-amplitude array has an invalid shape")
            if vectors.shape != (hopping_count, dim_r):
                raise IntegrationError("PythTB hopping-vector array has an invalid shape")
            for index in range(hopping_count):
                displacement = None if dim_k == 0 else vectors[index].tolist()
                model.set_hop(
                    amplitudes[index],
                    int(orbital_pairs[index, 0]),
                    int(orbital_pairs[index, 1]),
                    displacement,
                    mode="set",
                )
    except IntegrationError:
        raise
    except Exception as exc:
        raise IntegrationError(f"could not reconstruct PythTB model from QALC data: {exc}") from exc

    k_point = imported.metadata.get("k_point_reduced")
    try:
        if k_point is None:
            reconstructed_matrix = np.asarray(
                model.hamiltonian(flatten_spin_axis=True),
                dtype=np.complex128,
            )
        else:
            k = np.asarray(k_point, dtype=np.float64)
            reconstructed_matrix = np.asarray(
                model.hamiltonian(
                    k_pts=k.reshape(1, -1),
                    flatten_spin_axis=True,
                )[0],
                dtype=np.complex128,
            )
        stored_matrix = imported.hamiltonian.assemble(format="dense")
    except Exception as exc:
        raise IntegrationError(
            f"could not verify reconstructed PythTB Hamiltonian: {exc}"
        ) from exc
    if reconstructed_matrix.shape != stored_matrix.shape or not np.allclose(
        reconstructed_matrix,
        stored_matrix,
        rtol=threshold,
        atol=threshold,
    ):
        difference = (
            float(np.max(np.abs(reconstructed_matrix - stored_matrix)))
            if reconstructed_matrix.shape == stored_matrix.shape
            else math.inf
        )
        raise IntegrationError(
            "reconstructed PythTB model does not reproduce the imported matrix "
            f"(max_abs_difference={difference})"
        )
    return model


def from_pythtb(
    model: Any,
    *,
    k_point: Any = None,
    params: Mapping[str, Any] | None = None,
    name: str = "PythTB Hamiltonian",
    hermiticity_tolerance: float = 1.0e-10,
) -> ImportedHamiltonian:
    """Import a PythTB 2.x TBModel Bloch Hamiltonian or finite Hamiltonian.

    For periodic models, supply one reduced-coordinate k-point. For a finite
    zero-dimensional PythTB model, omit k_point. PythTB's convention-I orbital
    position phases are retained exactly as produced by the upstream model.
    Spin indices are flattened into the QALC matrix basis.

    PythTB is optional; the adapter only calls the public TBModel.hamiltonian
    method and does not import PythTB itself.
    """
    method = getattr(model, "hamiltonian", None)
    if not callable(method):
        raise IntegrationError(
            "model must provide a callable PythTB 2.x hamiltonian method"
        )
    if params is not None and not isinstance(params, Mapping):
        raise IntegrationError("params must be a mapping or None")
    try:
        tolerance = float(hermiticity_tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise IntegrationError(
            "hermiticity_tolerance must be finite and non-negative"
        ) from exc
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise IntegrationError("hermiticity_tolerance must be finite and non-negative")

    call_kwargs: dict[str, Any] = {"flatten_spin_axis": True}
    reduced_k: list[float] | None = None
    if k_point is not None:
        raw_k = np.asarray(k_point)
        if np.iscomplexobj(raw_k):
            raise IntegrationError("PythTB k_point must be real-valued")
        try:
            k = np.asarray(raw_k, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise IntegrationError("PythTB k_point must be a finite one-dimensional vector") from exc
        if k.ndim != 1 or k.size < 1 or not np.all(np.isfinite(k)):
            raise IntegrationError("PythTB k_point must be a finite one-dimensional vector")
        reduced_k = [float(value) for value in k]
        call_kwargs["k_pts"] = k.reshape(1, -1)

    clean_params: dict[str, Any] = {}
    if params is not None:
        for key, value in params.items():
            if not isinstance(key, str) or not key:
                raise IntegrationError("PythTB parameter names must be non-empty strings")
            if not np.isscalar(value) or isinstance(value, (str, bytes, bool, np.bool_)):
                raise IntegrationError(
                    f"PythTB parameter {key!r} must be a finite numeric scalar; "
                    "parameter sweeps are not supported by this single-matrix adapter"
                )
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise IntegrationError(
                    f"PythTB parameter {key!r} must be a finite numeric scalar"
                ) from exc
            if not math.isfinite(numeric):
                raise IntegrationError(
                    f"PythTB parameter {key!r} must be finite"
                )
            clean_params[key] = numeric
    call_kwargs.update(clean_params)

    try:
        raw_matrix = method(**call_kwargs)
    except TypeError as exc:
        raise IntegrationError(
            "PythTB model.hamiltonian must support k_pts, flatten_spin_axis, "
            "and the supplied scalar model parameters"
        ) from exc
    except Exception as exc:
        raise IntegrationError(f"PythTB failed to construct its Hamiltonian: {exc}") from exc

    try:
        array = np.asarray(raw_matrix, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise IntegrationError("PythTB returned a non-numeric Hamiltonian array") from exc
    if k_point is not None:
        if array.ndim != 3 or array.shape[0] != 1:
            raise IntegrationError(
                "PythTB returned an unexpected shape for one k-point; "
                "parameter sweeps or unflattened spin axes are not supported"
            )
        matrix = array[0]
    else:
        matrix = array
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[0] != matrix.shape[1]:
        raise IntegrationError(
            "PythTB must return one square matrix; specify scalar parameters and one k-point"
        )
    if not np.all(np.isfinite(matrix.real)) or not np.all(np.isfinite(matrix.imag)):
        raise IntegrationError("PythTB Hamiltonian contains non-finite values")

    source_geometry = _extract_pythtb_geometry(model)
    source_snapshot, source_arrays = _snapshot_pythtb_source_model(
        model,
        parameters=clean_params,
        geometry=source_geometry,
    )
    metadata = {
        "provider": "PythTB",
        "source_type": type(model).__name__,
        "source_api": "TBModel.hamiltonian (PythTB 2.x)",
        "source_model_snapshot": source_snapshot,
        "energy_unit": "defined by the source model; not inferred or converted",
        "basis_order": "PythTB orbital order; spin flattened into orbital indices",
        "bloch_convention": (
            "PythTB tight-binding convention I, including orbital-position phases"
        ),
        "k_point_reduced": reduced_k,
        "parameters": clean_params,
        "source_geometry": source_geometry,
        "geometry": (
            "unit-cell lattice vectors, reduced orbital positions, periodic directions, "
            "and spin layout recorded in source_geometry when exposed by the model"
        ),
        "boundary_conditions": (
            "periodic directions are recorded; finite-cut construction and boundary "
            "details are not serialized"
        ),
    }
    return _wrap_external_matrix(
        matrix,
        name=name,
        metadata=metadata,
        tolerance=tolerance,
        auxiliary_arrays=source_arrays,
    )


def _snapshot_kwant_finite_geometry(
    system: Any,
    orbital_counts: NDArray[np.int64],
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Capture public finite-site positions for a matrix-reconstructable Kwant graph."""
    def unavailable(reason: str) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        return {
            "format": "qalc-kwant-finite-graph",
            "version": 1,
            "status": "matrix_only",
            "reason": reason,
            "site_count": int(orbital_counts.size),
        }, {}

    try:
        raw_sites = getattr(system, "sites")
        sites = list(raw_sites() if callable(raw_sites) else raw_sites)
    except Exception as exc:
        return unavailable(f"finalized Kwant site list is not available: {exc}")

    if len(sites) != int(orbital_counts.size) or not sites:
        return unavailable(
            "Kwant site list length does not match the imported orbital-count array"
        )

    positions: list[NDArray[np.float64]] = []
    dimensions: set[int] = set()
    family_names: list[str] = []
    site_tags: list[str] = []
    for index, site in enumerate(sites):
        try:
            position = np.asarray(site.pos, dtype=np.float64)
        except Exception as exc:
            return unavailable(f"Kwant site {index} has no readable numeric position: {exc}")
        if (
            position.ndim != 1
            or position.size < 1
            or not np.all(np.isfinite(position))
        ):
            return unavailable(f"Kwant site {index} position must be a finite non-empty vector")
        dimensions.add(int(position.size))
        positions.append(position)

        try:
            family = getattr(site, "family")
            family_name = getattr(family, "name", None)
            family_names.append(
                str(family_name) if family_name is not None else type(family).__name__
            )
        except Exception:
            family_names.append("unavailable")
        try:
            site_tags.append(repr(getattr(site, "tag")))
        except Exception:
            site_tags.append("unavailable")

    if len(dimensions) != 1:
        return unavailable("Kwant site positions have inconsistent real-space dimensions")
    position_matrix = np.stack(positions, axis=0)
    if not np.all(np.isfinite(position_matrix)):
        return unavailable("Kwant site-position array contains non-finite values")

    try:
        leads = getattr(system, "leads")
        lead_count = len(leads)
    except AttributeError:
        lead_count = None
    except Exception:
        lead_count = None

    snapshot = {
        "format": "qalc-kwant-finite-graph",
        "version": 1,
        "status": "serialized",
        "site_count": len(sites),
        "real_space_dimension": int(position_matrix.shape[1]),
        "site_positions_array": "kwant_site_positions",
        "source_site_family_names": family_names,
        "source_site_tags_repr": site_tags,
        "lead_count": lead_count,
        "reconstruction_scope": (
            "finite-region single-particle Hamiltonian and Cartesian site positions; "
            "original site families, lattice generators, translational symmetries and "
            "attached leads are not reconstructed"
        ),
        "position_unit": "defined by the source model; not inferred or converted",
    }
    return snapshot, {
        "kwant_site_positions": np.asarray(position_matrix, dtype=np.float64),
    }


def reconstruct_kwant_system(
    imported: ImportedHamiltonian,
    *,
    tolerance: float = 1.0e-10,
):
    """Rebuild a generic finite Kwant graph Hamiltonian from a QALC bundle.

    This reconstructs the finite region's numeric onsite and hopping blocks and
    public site positions. It does not recreate original site-family identity,
    lattice generators, symmetry, attached leads, or executable model code.
    """
    if not isinstance(imported, ImportedHamiltonian):
        raise TypeError("imported must be an ImportedHamiltonian")
    if imported.metadata.get("provider") != "Kwant":
        raise IntegrationError("imported model provider must be Kwant")
    try:
        threshold = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise IntegrationError("tolerance must be finite and non-negative") from exc
    if not math.isfinite(threshold) or threshold < 0.0:
        raise IntegrationError("tolerance must be finite and non-negative")

    snapshot = imported.metadata.get("source_model_snapshot")
    if (
        not isinstance(snapshot, Mapping)
        or snapshot.get("format") != "qalc-kwant-finite-graph"
        or snapshot.get("version") != 1
        or snapshot.get("status") != "serialized"
    ):
        raise IntegrationError(
            "this Kwant import does not contain a complete finite-site geometry snapshot"
        )

    array_name = snapshot.get("site_positions_array")
    if not isinstance(array_name, str) or array_name not in imported.auxiliary_arrays:
        raise IntegrationError("Kwant site-position auxiliary array is missing")
    try:
        positions = np.asarray(imported.auxiliary_arrays[array_name], dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise IntegrationError("Kwant site positions must be a numeric array") from exc

    raw_counts = imported.metadata.get("orbitals_per_site")
    if not isinstance(raw_counts, (tuple, list)) or not raw_counts:
        raise IntegrationError("Kwant per-site orbital counts are missing")
    if any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < 1
        for value in raw_counts
    ):
        raise IntegrationError("Kwant per-site orbital counts must be positive integers")
    counts = np.asarray(raw_counts, dtype=np.int64)
    site_count = int(counts.size)
    if (
        positions.ndim != 2
        or positions.shape[0] != site_count
        or positions.shape[1] < 1
        or not np.all(np.isfinite(positions))
    ):
        raise IntegrationError("Kwant site-position array has an invalid shape or values")
    if snapshot.get("site_count") != site_count:
        raise IntegrationError("Kwant snapshot site count conflicts with orbital metadata")

    matrix = imported.hamiltonian.assemble(format="csr")
    dimension = int(np.sum(counts))
    if matrix.shape != (dimension, dimension):
        raise IntegrationError("Kwant Hamiltonian dimension conflicts with site-orbital metadata")

    try:
        import kwant
    except ImportError as exc:
        raise IntegrationError(
            "reconstructing a Kwant finite graph requires the optional kwant package"
        ) from exc

    real_space_dimension = int(positions.shape[1])
    try:
        lattice = kwant.lattice.general(
            np.eye(real_space_dimension, dtype=np.float64),
            positions,
            norbs=counts.tolist() if site_count > 1 else int(counts[0]),
            name="qalc_snapshot",
        )
        families = (
            list(lattice.sublattices)
            if hasattr(lattice, "sublattices")
            else [lattice]
        )
        if len(families) != site_count:
            raise IntegrationError("Kwant generated an unexpected number of site families")
        sites = [
            family(*([0] * real_space_dimension))
            for family in families
        ]
        builder = kwant.Builder()
        offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))

        for site_index, site in enumerate(sites):
            start = int(offsets[site_index])
            stop = int(offsets[site_index + 1])
            onsite = matrix[start:stop, start:stop].toarray()
            builder[site] = onsite

        coordinate_to_site = np.repeat(
            np.arange(site_count, dtype=np.int64),
            counts,
        )
        coo = matrix.tocoo()
        source_site = coordinate_to_site[coo.row]
        target_site = coordinate_to_site[coo.col]
        forward = source_site < target_site
        pair_codes = np.unique(
            source_site[forward] * site_count + target_site[forward]
        )
        for code in pair_codes:
            left_site = int(code // site_count)
            right_site = int(code % site_count)
            selected = (
                forward
                & (source_site == left_site)
                & (target_site == right_site)
            )
            block = np.zeros(
                (int(counts[left_site]), int(counts[right_site])),
                dtype=np.complex128,
            )
            block[
                coo.row[selected] - int(offsets[left_site]),
                coo.col[selected] - int(offsets[right_site]),
            ] = coo.data[selected]
            if np.any(block):
                builder[sites[left_site], sites[right_site]] = block

        finalized = builder.finalized()
        rebuilt_matrix, rebuilt_to_norb, rebuilt_from_norb = (
            finalized.hamiltonian_submatrix(sparse=True, return_norb=True)
        )
    except IntegrationError:
        raise
    except Exception as exc:
        raise IntegrationError(f"could not reconstruct finite Kwant graph: {exc}") from exc

    rebuilt_to = np.asarray(rebuilt_to_norb)
    rebuilt_from = np.asarray(rebuilt_from_norb)
    if (
        not np.issubdtype(rebuilt_to.dtype, np.integer)
        or not np.issubdtype(rebuilt_from.dtype, np.integer)
        or not np.array_equal(rebuilt_to, rebuilt_from)
    ):
        raise IntegrationError("reconstructed Kwant system returned an inconsistent orbital layout")
    rebuilt_to = np.asarray(rebuilt_to, dtype=np.int64)
    if rebuilt_to.shape != (site_count,) or not np.array_equal(
        np.sort(rebuilt_to), np.sort(counts)
    ):
        raise IntegrationError("reconstructed Kwant orbital counts do not match the source model")

    try:
        site_to_rebuilt_index = {
            site: index for index, site in enumerate(finalized.sites)
        }
        rebuilt_offsets = np.concatenate(
            ([0], np.cumsum(rebuilt_to, dtype=np.int64))
        )
        permutation_parts: list[NDArray[np.int64]] = []
        for original_index, site in enumerate(sites):
            rebuilt_index = site_to_rebuilt_index[site]
            if int(rebuilt_to[rebuilt_index]) != int(counts[original_index]):
                raise IntegrationError(
                    "reconstructed Kwant site ordering has incompatible orbital counts"
                )
            permutation_parts.append(
                np.arange(
                    int(rebuilt_offsets[rebuilt_index]),
                    int(rebuilt_offsets[rebuilt_index + 1]),
                    dtype=np.int64,
                )
            )
        permutation = np.concatenate(permutation_parts)
    except IntegrationError:
        raise
    except Exception as exc:
        raise IntegrationError(f"could not map reconstructed Kwant basis ordering: {exc}") from exc

    reordered = rebuilt_matrix.tocsr()[permutation, :][:, permutation]
    difference = (reordered - matrix).tocsr()
    difference.eliminate_zeros()
    absolute_error = (
        float(np.max(np.abs(difference.data)))
        if difference.nnz
        else 0.0
    )
    scale = max(
        1.0,
        float(np.max(np.abs(matrix.data))) if matrix.nnz else 0.0,
    )
    if absolute_error > threshold * scale:
        raise IntegrationError(
            "reconstructed Kwant graph does not reproduce the imported Hamiltonian "
            f"(relative_max_abs_error={absolute_error / scale})"
        )
    return finalized


def from_kwant(
    system: Any,
    *,
    params: Mapping[str, Any] | None = None,
    name: str = "Kwant Hamiltonian",
    hermiticity_tolerance: float = 1.0e-10,
) -> ImportedHamiltonian:
    """Import a finite Kwant system through hamiltonian_submatrix().

    A Kwant installation is not required by QALC itself. Pass a finalized
    finite system whose hamiltonian_submatrix method supports sparse=True and
    return_norb=True. Parameter values are recorded as JSON-compatible metadata.
    """
    if not callable(getattr(system, "hamiltonian_submatrix", None)):
        raise IntegrationError(
            "system must provide a callable hamiltonian_submatrix method"
        )
    if not math.isfinite(float(hermiticity_tolerance)) or hermiticity_tolerance < 0.0:
        raise IntegrationError("hermiticity_tolerance must be finite and non-negative")
    if params is not None and not isinstance(params, Mapping):
        raise IntegrationError("params must be a mapping or None")

    call_kwargs: dict[str, Any] = {
        "sparse": True,
        "return_norb": True,
    }
    if params is not None:
        call_kwargs["params"] = dict(params)
    try:
        result = system.hamiltonian_submatrix(**call_kwargs)
    except TypeError as exc:
        raise IntegrationError(
            "Kwant system must support hamiltonian_submatrix(sparse=True, "
            "return_norb=True, params=...)"
        ) from exc
    except Exception as exc:
        raise IntegrationError(f"Kwant failed to construct its Hamiltonian: {exc}") from exc

    if not isinstance(result, tuple) or len(result) != 3:
        raise IntegrationError(
            "Kwant must return (matrix, to_norb, from_norb) when return_norb=True"
        )
    matrix, to_norb_raw, from_norb_raw = result
    raw_to_norb = np.asarray(to_norb_raw)
    raw_from_norb = np.asarray(from_norb_raw)
    if not np.issubdtype(raw_to_norb.dtype, np.integer) or not np.issubdtype(
        raw_from_norb.dtype, np.integer
    ):
        raise IntegrationError("Kwant orbital-count arrays must contain integers")
    try:
        to_norb = np.asarray(raw_to_norb, dtype=np.int64)
        from_norb = np.asarray(raw_from_norb, dtype=np.int64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise IntegrationError("Kwant orbital-count arrays are invalid") from exc
    if to_norb.ndim != 1 or from_norb.ndim != 1:
        raise IntegrationError("Kwant orbital-count arrays must be one-dimensional")
    if not np.array_equal(to_norb, from_norb):
        raise IntegrationError(
            "Kwant returned different row and column orbital layouts; "
            "QALC requires a square Hamiltonian in one consistent basis ordering"
        )
    if np.any(to_norb < 1):
        raise IntegrationError("Kwant orbital counts must be positive")
    matrix_shape = getattr(matrix, "shape", None)
    if matrix_shape is None or tuple(matrix_shape) != (int(np.sum(to_norb)), int(np.sum(from_norb))):
        raise IntegrationError(
            "Kwant matrix shape does not match the imported site-orbital layout"
        )

    source_snapshot, source_arrays = _snapshot_kwant_finite_geometry(
        system,
        to_norb,
    )
    metadata = {
        "provider": "Kwant",
        "source_type": type(system).__name__,
        "energy_unit": "defined by the source model; not inferred or converted",
        "basis_order": "Kwant finalized-system site order; per-site orbital counts recorded",
        "orbitals_per_site": to_norb.tolist(),
        "geometry": (
            "Cartesian site positions and source site labels are recorded when the "
            "finalized system exposes them"
        ),
        "boundary_conditions": (
            "snapshot reconstruction creates the finite-region graph Hamiltonian; "
            "original leads and translational symmetries are not restored"
        ),
        "source_model_snapshot": source_snapshot,
        "parameters": {} if params is None else dict(params),
    }
    return _wrap_external_matrix(
        matrix,
        name=name,
        metadata=metadata,
        tolerance=float(hermiticity_tolerance),
        auxiliary_arrays=source_arrays,
    )


__all__ = [
    "ImportedHamiltonian",
    "IntegrationError",
    "Wannier90HR",
    "Wannier90TB",
    "from_external_matrix",
    "from_kwant",
    "parse_wannier90_hr",
    "parse_wannier90_tb",
    "parse_wannier90_wsvec",
    "read_wannier90_hr",
    "read_wannier90_tb",
    "read_wannier90_wsvec",
    "from_pythtb",
    "reconstruct_pythtb_model",
    "reconstruct_kwant_system",
    "reconstruct_wannier90_hr",
    "reconstruct_wannier90_tb",
]
