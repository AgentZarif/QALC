import unittest
import numpy as np
from scipy import sparse
from qalc_basis import spinful_basis
from qalc_hamiltonian import Hamiltonian, HamiltonianError
from qalc_symmetry import spinful_time_reversal_unitary, symmetry_residual, audit_symmetries

class SymmetryTests(unittest.TestCase):
    def test_spinful_time_reversal_square_minus_one(self):
        b=spinful_basis(3); u=spinful_time_reversal_unitary(b)
        np.testing.assert_allclose((u@u.conjugate()).toarray(),-np.eye(6))
    def test_real_spin_independent_hopping_is_time_reversal_invariant(self):
        b=spinful_basis(2); u=spinful_time_reversal_unitary(b)
        # lift spin-independent real hopping to site-major spin basis
        from qalc_modeling import onsite_block_term
        mat=np.kron(np.array([[0,1],[1,0]]),np.eye(2))
        h=Hamiltonian(4,[__import__('qalc_hamiltonian').HamiltonianTerm('h',mat)])
        self.assertLess(symmetry_residual(h,u,antiunitary=True),1e-14)
        self.assertTrue(audit_symmetries(h,time_reversal=u).time_reversal)
    def test_zeeman_breaks_time_reversal(self):
        b=spinful_basis(1); u=spinful_time_reversal_unitary(b)
        h=Hamiltonian(2,[__import__('qalc_hamiltonian').HamiltonianTerm('z',np.diag([1.,-1.]))])
        self.assertGreater(symmetry_residual(h,u,antiunitary=True),0.9)
    def test_chiral_ssh_hamiltonian(self):
        h=Hamiltonian(2,[__import__('qalc_hamiltonian').HamiltonianTerm('ssh',np.array([[0,1],[1,0]]))])
        gamma=np.diag([1.,-1.])
        self.assertLess(symmetry_residual(h,gamma,sign=-1),1e-14)
    def test_invalid_nonunitary_operator_rejected(self):
        h=Hamiltonian(2,[__import__('qalc_hamiltonian').HamiltonianTerm('h',np.eye(2))])
        with self.assertRaises(HamiltonianError): symmetry_residual(h,np.diag([1.,2.]))
    def test_audit_does_not_claim_classification(self):
        h=Hamiltonian(2,[__import__('qalc_hamiltonian').HamiltonianTerm('h',np.eye(2))])
        self.assertEqual(audit_symmetries(h).to_dict()['classification'],'NOT_ASSIGNED')

if __name__=='__main__': unittest.main()
