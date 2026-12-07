"""External-model interoperability for QALC.

The first adapters target Wannier90 real-space Hamiltonian files and finite
Kwant systems. Optional upstream packages are not imported at module import
time; the Kwant adapter uses the documented system matrix method by duck typing.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from qalc_hamiltonian import Hamiltonian, HamiltonianError, HamiltonianValidation


class IntegrationError(ValueError):
    """Raised when an external model cannot be imported without ambiguity."""


@dataclass(frozen=True)
class ImportedHamiltonian:
    """A QALC Hamiltonian together with import provenance and validation."""

    hamiltonian: Hamiltonian
    metadata: dict[str, Any]
    validation: HamiltonianValidation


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

        phases = np.exp(2.0j * np.pi * (self.r_vectors @ k))
        weights = phases / self.degeneracies
        matrix = np.einsum(
            "r,rij->ij",
            weights,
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
        metadata = {
            "provider": "Wannier90",
            "source_path": self.source_path,
            "source_format": "seedname_hr.dat",
            "num_wann": self.num_wann,
            "nrpts": self.nrpts,
            "k_point_reduced": [float(x) for x in k],
            "bloch_convention": "sum_R exp(+2 pi i k.R) H(R) / ndegen(R)",
            "energy_unit": "eV",
            "basis": "Wannier functions; orbital labels and centres not inferred",
        }
        return _wrap_external_matrix(
            matrix,
            name=model_name,
            metadata=metadata,
            tolerance=float(hermiticity_tolerance),
        )


def _wrap_external_matrix(
    matrix: Any,
    *,
    name: str,
    metadata: Mapping[str, Any],
    tolerance: float,
    overlap: Any = None,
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


def read_wannier90_hr(
    path: str | Path,
    *,
    max_records: int = 5_000_000,
) -> Wannier90HR:
    """Read a Wannier90 seedname_hr.dat file from disk."""
    source = Path(path)
    try:
        content = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise IntegrationError(f"could not read Wannier90 file {source}: {exc}") from exc
    return parse_wannier90_hr(
        content,
        source_path=str(source),
        max_records=max_records,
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
    metadata = {
        "provider": "PythTB",
        "source_type": type(model).__name__,
        "source_api": "TBModel.hamiltonian (PythTB 2.x)",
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
    )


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

    metadata = {
        "provider": "Kwant",
        "source_type": type(system).__name__,
        "energy_unit": "defined by the source model; not inferred or converted",
        "basis_order": "Kwant finalized-system site order; per-site orbital counts recorded",
        "orbitals_per_site": to_norb.tolist(),
        "geometry": "not serialized by this adapter",
        "boundary_conditions": "not inferred; remain those of the imported finalized system",
        "parameters": {} if params is None else dict(params),
    }
    return _wrap_external_matrix(
        matrix,
        name=name,
        metadata=metadata,
        tolerance=float(hermiticity_tolerance),
    )


__all__ = [
    "ImportedHamiltonian",
    "IntegrationError",
    "Wannier90HR",
    "from_external_matrix",
    "from_kwant",
    "parse_wannier90_hr",
    "read_wannier90_hr",
    "from_pythtb",
]
