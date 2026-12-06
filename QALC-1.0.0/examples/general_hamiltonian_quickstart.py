"""Small example of QALC's 0.8.0 model-agnostic Hamiltonian interface."""

import numpy as np
from scipy import sparse

from qalc_hamiltonian import Hamiltonian, HamiltonianTerm


# Compose an onsite term and a nearest-neighbor term without choosing a
# particular lattice builder. The terms are promoted to sparse CSR storage.
onsite = HamiltonianTerm("onsite", sparse.diags([0.0, 0.1, 0.2, 0.3]))
hopping = HamiltonianTerm(
    "hopping",
    sparse.diags([-1.0, -1.0, -1.0], offsets=1)
    + sparse.diags([-1.0, -1.0, -1.0], offsets=-1),
)
model = Hamiltonian(4, [onsite, hopping], name="four-state chain")

report = model.validate()
if not report.valid:
    raise RuntimeError(report.to_dict())

spectrum = model.eigenpairs(k=4)
print("validation:", report.status)
print("eigenvalues:", np.round(spectrum.eigenvalues, 8))
print("relative residuals:", spectrum.residuals)

# Non-orthogonal basis example: H c = E S c.
overlap = sparse.diags([1.0, 1.1, 1.2, 1.3])
nonorthogonal = Hamiltonian(4, [onsite, hopping], overlap=overlap)
print("generalized eigenvalues:", nonorthogonal.eigenpairs(k=4).eigenvalues)
