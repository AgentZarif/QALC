"""Numerical symmetry diagnostics for finite one-particle Hamiltonians.

Antiunitary symmetries are represented as U K, where K is complex
conjugation.  This module tests supplied/constructed operators; it does not
infer a physical symmetry from matrix shape alone or assign a full AZ class
without explicit symmetry operators and convention checks.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy import sparse
from qalc_basis import SiteBasis, BasisError
from qalc_hamiltonian import Hamiltonian, HamiltonianError


def _csr(a):
    m = sparse.csr_matrix(a, dtype=np.complex128)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] == 0:
        raise HamiltonianError("symmetry operator must be non-empty and square")
    if not np.all(np.isfinite(m.data)):
        raise HamiltonianError("symmetry operator must be finite")
    return m


def _relative(a, b):
    d = a - b
    den = max(float(sparse.linalg.norm(a)), float(sparse.linalg.norm(b)), 1.0)
    return float(sparse.linalg.norm(d) / den)


def spinful_time_reversal_unitary(basis: SiteBasis) -> sparse.csr_matrix:
    """Return U for T=U K, with T|up>=|down>, T|down>=-|up>.

    Every internal state must belong to exactly one declared spin pair. This
    avoids silently assigning an arbitrary time-reversal action to orbitals.
    """
    if not isinstance(basis, SiteBasis):
        raise TypeError("basis must be a SiteBasis")
    covered = {i for pair in basis.spin_pairs for i in pair}
    if covered != set(range(basis.n_internal)):
        raise BasisError("time reversal requires every internal state to belong to a declared spin pair")
    rows=[]; cols=[]; vals=[]
    for site in range(basis.n_sites):
        off=site*basis.n_internal
        for up,down in basis.spin_pairs:
            rows.extend((off+down,off+up)); cols.extend((off+up,off+down)); vals.extend((1,-1))
    return sparse.coo_matrix((vals,(rows,cols)),shape=(basis.dimension,basis.dimension),dtype=np.complex128).tocsr()


def symmetry_residual(hamiltonian: Hamiltonian, unitary, *, sign: int = 1, antiunitary: bool = False) -> float:
    """Relative residual for U H U† = sign H, or U H* U† = sign H."""
    if sign not in (-1,1): raise ValueError("sign must be +1 or -1")
    h=hamiltonian.assemble()
    u=_csr(unitary)
    if u.shape != h.shape: raise HamiltonianError("symmetry operator dimension does not match Hamiltonian")
    ident=sparse.identity(h.shape[0],format='csr',dtype=np.complex128)
    unitary_error=_relative(u.getH()@u,ident)
    if unitary_error > 1e-10: raise HamiltonianError(f"symmetry operator is not unitary (residual {unitary_error:.3e})")
    transformed=u @ (h.conjugate() if antiunitary else h) @ u.getH()
    return _relative(transformed, sign*h)


@dataclass(frozen=True)
class SymmetryAudit:
    time_reversal_residual: float | None
    particle_hole_residual: float | None
    chiral_residual: float | None
    tolerance: float
    @property
    def time_reversal(self): return None if self.time_reversal_residual is None else self.time_reversal_residual <= self.tolerance
    @property
    def particle_hole(self): return None if self.particle_hole_residual is None else self.particle_hole_residual <= self.tolerance
    @property
    def chiral(self): return None if self.chiral_residual is None else self.chiral_residual <= self.tolerance
    def to_dict(self):
        return {"time_reversal":self.time_reversal,"time_reversal_residual":self.time_reversal_residual,
                "particle_hole":self.particle_hole,"particle_hole_residual":self.particle_hole_residual,
                "chiral":self.chiral,"chiral_residual":self.chiral_residual,"tolerance":self.tolerance,
                "classification":"NOT_ASSIGNED"}


def audit_symmetries(hamiltonian: Hamiltonian, *, time_reversal=None, particle_hole=None, chiral=None, tolerance: float=1e-10) -> SymmetryAudit:
    """Audit supplied symmetries. Antiunitary operators are U in U K form."""
    tol=float(tolerance)
    if not math.isfinite(tol) or tol <= 0: raise ValueError("tolerance must be finite and positive")
    tr=None if time_reversal is None else symmetry_residual(hamiltonian,time_reversal,sign=1,antiunitary=True)
    ph=None if particle_hole is None else symmetry_residual(hamiltonian,particle_hole,sign=-1,antiunitary=True)
    ch=None if chiral is None else symmetry_residual(hamiltonian,chiral,sign=-1,antiunitary=False)
    return SymmetryAudit(tr,ph,ch,tol)
