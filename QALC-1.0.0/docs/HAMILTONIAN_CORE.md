# QALC Hamiltonian Core (0.8.0; retained in 0.8.1)

## Purpose and scope

`qalc_hamiltonian.py` introduces an additive, model-agnostic matrix layer. It is intended to let later QALC modules construct and analyze Hamiltonians without forcing every model to use the original geometric tight-binding builder.

The central representation is

\[
H=\sum_{a=1}^{N_t} c_a H_a,
\]

where each named term `H_a` is a finite square matrix and each coefficient `c_a` is a finite real or complex scalar. Matrices are copied into complex CSR sparse storage. No assumptions are made about lattice type, dimension, spin, particle content, or physical units.

This interface is a matrix-level foundation, not a universal physical-model language. Model builders, basis metadata, geometry adapters, units, and domain-specific observables remain separate work.

## Basic composition

```python
import numpy as np
from qalc_hamiltonian import Hamiltonian, HamiltonianTerm

onsite = HamiltonianTerm("onsite", np.diag([0.0, 0.2, 0.4]))
hopping_matrix = np.array([
    [0.0, -1.0, 0.0],
    [-1.0, 0.0, -1.0],
    [0.0, -1.0, 0.0],
])
hopping = HamiltonianTerm("nearest-neighbor hopping", hopping_matrix)

model = Hamiltonian(3, [onsite, hopping], name="three-site chain")
H = model.assemble()                  # scipy.sparse.csr_matrix
report = model.validate()             # machine-readable audit
```

A term may also be assigned a coefficient:

```python
model.add_term(HamiltonianTerm("scaled perturbation", perturbation, 0.25))
```

Hermiticity is checked on the assembled operator. Individual terms are not required to be Hermitian because valid decompositions can contain conjugate pairs or non-Hermitian components whose sum is Hermitian.

## Non-orthogonal basis

An optional overlap matrix `S` represents a non-orthogonal basis:

```python
model = Hamiltonian(
    dimension=3,
    terms=[onsite, hopping],
    overlap=overlap_matrix,
)
```

The generalized eigenproblem is

\[
Hc=ESc.
\]

For a Hermitian generalized eigenproblem, `S` must be Hermitian positive definite. `validate()` checks overlap Hermiticity and checks positive definiteness by a dense eigenvalue calculation when the dimension is at most 256. For larger matrices it emits a warning rather than claiming that positive definiteness has been established. Sparse generalized eigensolvers require a positive-definite overlap; users must not interpret a successful structural check alone as proof of that condition for large systems.

## Eigenpairs

```python
result = model.eigenpairs(k=4, which="SA")
print(result.eigenvalues)
print(result.residuals)
```

Supported selection modes are:

- `SA`: smallest algebraic eigenvalues (default).
- `LA`: largest algebraic eigenvalues.
- `SM`: eigenvalues smallest in magnitude.
- `LM`: eigenvalues largest in magnitude.
- `sigma=<energy>`: shift-invert selection near a target energy.

Sparse problems use `scipy.sparse.linalg.eigsh`. Small systems and near-full-spectrum requests use `scipy.linalg.eigh`. Automatic dense fallback is capped at 512 basis states by default; the `dense_limit` parameter can lower or raise this guard deliberately. The guard prevents a request for almost all eigenpairs from unexpectedly allocating a large dense matrix. Raising the limit is the caller's responsibility and should be done with memory requirements in mind.

Eigenvalues are returned in ascending algebraic order. `EigenResult.orthogonality_residual` records the normalized Frobenius deviation of `V† S V` from the identity, and `EigenResult.warnings` forwards any validation caveats (notably an unproven large overlap positive-definiteness condition). `EigenResult.residuals` contains relative residuals for `H v - E S v` (with `S=I` for an orthonormal basis). Residuals measure numerical consistency; they do not validate the physical model or the appropriateness of the basis.

## Validation semantics

`Hamiltonian.validate()` reports:

- dimension, term count, and assembled nonzero count;
- relative Hermiticity residual of `H`;
- relative Hermiticity residual of `S`, when supplied;
- smallest overlap eigenvalue when the modest-size dense check is performed;
- errors and warnings.

The default requires a Hermitian Hamiltonian. `require_hermitian=False` is available for representation and structural inspection of non-Hermitian models, but `eigenpairs()` deliberately requires Hermiticity. A dedicated non-Hermitian eigensolver and biorthogonal observables are not part of 0.8.0.

## Compatibility

Existing QALC model builders and the Cayley propagator are unchanged. An existing sparse matrix can be wrapped with `Hamiltonian.from_matrix(matrix)`. The test suite checks this adapter against the analytic periodic-chain spectrum.

## Known limitations

- This is a matrix assembly layer, not yet a symbolic operator algebra or composable geometry language.
- There is no automatic basis ordering, unit conversion, spatial metadata, or physical-term registry.
- Large overlap-matrix positive-definiteness is not proven by `validate()`.
- Generalized sparse eigensolver conditioning and shift-invert factorization can still be expensive.
- Non-Hermitian eigenvalue solvers and time-dependent Hamiltonian composition are not implemented here.
- Initial external import adapters are being developed separately in qalc_integrations.py: Wannier90 seedname_hr.dat Bloch matrices and finite Kwant system matrices. They do not infer missing lattice, basis, unit, or boundary metadata.
- A mathematically valid matrix is not automatically a physically valid model.


## External-model interoperability (QALC 2.0 development)

The matrix core remains provider-neutral. Initial adapters in qalc_integrations.py convert selected external Hamiltonians into this representation only after recording source metadata and passing a Hermiticity audit. The Wannier90 adapter evaluates a Bloch matrix at an explicitly supplied reduced k-point; it does not infer lattice vectors or turn a periodic model into a finite flake. The Kwant adapter imports the finalized system matrix in Kwant's site order and records the per-site orbital multiplicities. See the QALC 2.0 roadmap for supported scope and release gates.
