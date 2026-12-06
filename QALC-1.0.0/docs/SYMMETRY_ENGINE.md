# QALC symmetry diagnostics (0.8.4)

QALC 0.8.4 adds numerical tests for unitary and antiunitary symmetries of finite one-particle Hamiltonians.

## Conventions

An antiunitary symmetry is represented as `T = U K`, where `K` is complex conjugation. The tested relations are:

- Time reversal: `U H* U† = +H`.
- Particle-hole: `U H* U† = -H`.
- Chiral/unitary sublattice symmetry: `Γ H Γ† = -H`.

The routine `symmetry_residual` returns a relative Frobenius residual. Operators are required to be unitary. `audit_symmetries` reports whether each supplied operator passes the requested tolerance.

`spinful_time_reversal_unitary(basis)` constructs the standard spin-1/2 time-reversal unitary in the site's declared spin-pair ordering, with `T|up> = |down>` and `T|down> = -|up>`. It requires every internal state to be covered by a declared spin pair; it does not guess how unpaired orbital states transform.

## Important limitations

- The user must supply physically correct particle-hole and chiral operators. QALC does not infer them from matrix dimension or spectrum.
- This release deliberately does **not** assign an Altland-Zirnbauer symmetry class. A complete classification requires careful treatment of symmetry squares, compatible operator conventions, dimension, and (for crystalline classes) spatial symmetry representations.
- The checks are finite-matrix numerical diagnostics, not formal proofs.
- Generalized non-orthogonal-basis symmetry representations are not yet implemented; current symmetry tests apply to the assembled matrix in an orthonormal basis.

## Minimal example

```python
import numpy as np
from qalc_basis import spinful_basis
from qalc_hamiltonian import Hamiltonian, HamiltonianTerm
from qalc_symmetry import spinful_time_reversal_unitary, audit_symmetries

basis = spinful_basis(2)
H = np.kron(np.array([[0., 1.], [1., 0.]]), np.eye(2))
model = Hamiltonian.from_matrix(H)
T_unitary = spinful_time_reversal_unitary(basis)
report = audit_symmetries(model, time_reversal=T_unitary)
print(report.to_dict())
```
